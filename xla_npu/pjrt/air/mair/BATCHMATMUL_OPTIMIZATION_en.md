# Optimized Conversion from DotGeneralOp to Ascend Ops

## Problem Analysis

Log and error message analysis shows that the MatMul operation of Ascend has a problem in processing the batch dimension:

**Original error**:

```text
OpName:[MatMul215] "[InferShape] The k-axis of a(8) and b(14) tensors must be the same"
```

**Input shapes**:

- lhs: `[14, 8, 64]`
- rhs: `[1, 14, 64, 8]`

**After conversion**:

- lhs: `[14, 8, 64]`
- rhs: `[14, 64, 8]`

**Problem**: Ascend MatMul interprets `[14, 8, 64]` as K=8 and `[14, 64, 8]` as K=14, causing a K-axis mismatch.

## Solution

### Comparison of Ascend MatMul Operations

Analysis of the Ascend op definitions shows the following MatMul operations:

1. **MatMul**: basic matrix multiplication, which may not support the batch dimension
   - Inputs: x1, x2, bias (optional)
   - Attributes: transpose_x1, transpose_x2
   - Applicable to: 2D matrix multiplication `[M, K] x [K, N] -> [M, N]`

2. **BatchMatMul**: matrix multiplication that specifically supports the batch dimension
   - Inputs: x1, x2
   - Attributes: adj_x1, adj_x2
   - Applicable to: batch matrix multiplication `[batch..., M, K] x [batch..., K, N] -> [batch..., M, N]`

3. **MatMulV2**: the enhanced version, which supports more data types
   - Inputs: x1, x2, bias (optional), offset_w (optional)
   - Attributes: transpose_x1, transpose_x2, offset_x
   - Applicable to: scenarios that require more data types

### Optimization Strategy

Select the most appropriate Ascend op based on the input features of StableHLO `dot_general`:

| Scenario | StableHLO dot_general | Ascend Op | Input Shape |
| ------ | ---------------------- | ----------- | ---------- |
| Without batch dimensions | `contracting_dims = [1] x [0]` | MatMul | `[M, K] x [K, N]` |
| With batch dimensions | `batching_dims = [0] x [1]` | BatchMatMul | `[B, M, K] x [B, K, N]` |

## Implementation Details

### 1. Adding the BatchMatMulOp Definition

Add the following to `mair_ops.td`:

```td
def Air_BatchMatMulOp : Air_Op<"BatchMatMul", [Pure]> {
  let summary = "Batch matrix multiplication operation";
  let description = [{
    Performs batch matrix multiplication on two input tensors.
    Supports batch dimensions: [batch..., M, K] x [batch..., K, N] -> [batch..., M, N]
  }];

  let arguments = (ins
    Air_Tensor:$x1,
    Air_Tensor:$x2,
    DefaultValuedAttr<BoolAttr, "false">:$adj_x1,
    DefaultValuedAttr<BoolAttr, "false">:$adj_x2
  );

  let results = (outs
    Air_Tensor:$output
  );
}
```

### 2. Modifying ConvertMatMulOp

Select different operations based on whether batch dimensions exist:

```cpp
if (!lhsBatchingDims.empty()) {
  // With batch dimensions, use BatchMatMul
  lhsReshapeShape = {lhsBatchSize, lhsNonContractSize, lhsContractSize};
  rhsReshapeShape = {rhsBatchSize, rhsContractSize, rhsNonContractSize};

  matmulResultShape = {lhsBatchSize, lhsNonContractSize, rhsNonContractSize};
  matmulResult = rewriter.create<BatchMatMulOp>(
      op.getLoc(), matmulResultType, lhsReshaped, rhsReshaped,
      false, false).getResult();
} else {
  // Without batch dimensions, use MatMul
  lhsReshapeShape = {lhsNonContractSize, lhsContractSize};
  rhsReshapeShape = {rhsContractSize, rhsNonContractSize};

  matmulResultShape = {lhsNonContractSize, rhsNonContractSize};
  matmulResult = rewriter.create<MatMulOp>(
      op.getLoc(), matmulResultType, lhsReshaped, rhsReshaped,
      nullptr, false, false).getResult();
}
```

### 3. Conversion Process

#### Example 1: With batch dimensions

**Input**:

```mlir
stablehlo.dot_general %299, %296,
  batching_dims = [0] x [1],
  contracting_dims = [2] x [2]
  : (tensor<14x8x64xf32>, tensor<1x14x64x8xf32>) -> tensor<14x8x1x8xf32>
```

**Conversion steps**:

1. Dimension identification:
   - lhs: `[14, 8, 64]` → batch=14, M=8, K=64
   - rhs: `[1, 14, 64, 8]` → batch=14, K=64, N=8

2. Transpose:
   - lhs: `[14, 8, 64]` → `[14, 8, 64]` (no transpose needed)
   - rhs: `[1, 14, 64, 8]` → `[14, 64, 1, 8]` → `[14, 64, 8]`

3. Reshape:
   - lhs: `[14, 8, 64]` → `[14, 8, 64]`
   - rhs: `[14, 64, 8]` → `[14, 64, 8]`

4. BatchMatMul:
   - `[14, 8, 64]` x `[14, 64, 8]` → `[14, 8, 8]`

5. Reshape:
   - `[14, 8, 8]` → `[14, 8, 1, 8]`

#### Example 2: Without batch dimensions

**Input**:

```mlir
stablehlo.dot_general %24, %arg13,
  contracting_dims = [2] x [0]
  : (tensor<1x8x896xf32>, tensor<896x128xf32>) -> tensor<1x8x128xf32>
```

**Conversion steps**:

1. Dimension identification:
   - lhs: `[1, 8, 896]` → M=8, K=896
   - rhs: `[896, 128]` → K=896, N=128

2. Reshape:
   - lhs: `[1, 8, 896]` → `[8, 896]`
   - rhs: `[896, 128]` → `[896, 128]`

3. MatMul:
   - `[8, 896]` x `[896, 128]` → `[8, 128]`

4. Reshape:
   - `[8, 128]` → `[1, 8, 128]`

## Advantages

1. **Semantic correctness**: BatchMatMul correctly processes the batch dimension
2. **Performance optimization**: avoids unnecessary dimension flattening and restoration operations
3. **Code clarity**: selects the most appropriate operation based on input features
4. **Extensibility**: makes it easy to support more MatMul variants

## Modified Files

1. **mair_ops.td**: adds the BatchMatMulOp definition
2. **mair_passes.cc**: modifies ConvertMatMulOp to select different operations based on the batch dimension

## Testing Suggestions

It is recommended that you create the following test cases:

1. **dot_general without batch dimensions** → use MatMul
2. **dot_general with batch dimensions** → use BatchMatMul
3. **dot_general with multiple batch dimensions** → verify the multi-batch support of BatchMatMul
4. **Boundary cases**: dimensions with a size of 1

## Summary

By analyzing the different MatMul operations of Ascend, we optimized the conversion from StableHLO `dot_general` to Ascend ops:

- **Without batch dimensions**: use MatMul to keep the original 2D matrix multiplication semantics
- **With batch dimensions**: use BatchMatMul to correctly process the batch dimension

This optimization not only resolves the K-axis mismatch problem but also improves the efficiency and correctness of the conversion.
