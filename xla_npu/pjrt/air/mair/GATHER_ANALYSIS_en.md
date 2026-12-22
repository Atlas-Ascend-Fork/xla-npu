# Conversion Analysis from StableHLO GatherOp to Ascend Ops

## Problem Background

The stablehlo.gather example provided by the user:

```mlir
%13 = "stablehlo.gather"(%arg0, %5) <{
  dimension_numbers = #stablehlo.gather<
    offset_dims = [2],
    collapsed_slice_dims = [0],
    start_index_map = [0],
    index_vector_dim = 2
  >,
  slice_sizes = array<i64: 1, 896>
}> : (tensor<151936x896xf32>, tensor<1x8x1xi32>) -> tensor<1x8x896xf32>
```

## Semantic Analysis of StableHLO Gather

### Inputs

- **operand**: `tensor<151936x896xf32>` - the tensor to gather from
- **start_indices**: `tensor<1x8x1xi32>` - the start indices

### Parameters

- **offset_dims = [2]**: positions of the slice dimensions in the result
- **collapsed_slice_dims = [0]**: collapsed slice dimensions
- **start_index_map = [0]**: dimensions of the operand that the indices map to
- **index_vector_dim = 2**: dimension of the index vector (the last dimension)
- **slice_sizes = [1, 896]**: size of each slice

### Output

- **result**: `tensor<1x8x896xf32>`

### Semantic Explanation

1. **Index interpretation**:
   - start_indices shape: `[1, 8, 1]`
   - index_vector_dim = 2 indicates that the last dimension is the index vector
   - Therefore there are `1 * 8 = 8` indices, each of which is a scalar (because the last dimension has a size of 1)

2. **Slice gathering**:
   - Each index gathers a slice from dimension 0 of the operand
   - slice_sizes = [1, 896] indicates the size of each slice
   - collapsed_slice_dims = [0] indicates that dimension 0 of the slice is collapsed
   - Therefore the actual gathered slice size is [896] (dimension 0 is collapsed)

3. **Result assembly**:
   - offset_dims = [2] indicates that the slice dimensions are at position 2 of the result
   - Result shape: `[1, 8, 896]`
   - [1, 8] comes from the batch dimensions of start_indices
   - 896 comes from the slice

### Computation Process

```python
# Pseudocode
result = zeros([1, 8, 896])
for i in range(1):
  for j in range(8):
    index = start_indices[i, j, 0]  # Scalar index
    slice = operand[index:index+1, :]  # [1, 896]
    slice_collapsed = squeeze(slice, dim=0)  # [896] (collapsed_slice_dims = [0])
    result[i, j, :] = slice_collapsed
```

## Comparison of Ascend Gather Operations

### 1. GatherV2

```python
def GatherV2(x: Tensor, indices: Tensor, axis: int, batch_dims: int = 0):
    """
    REG_OP(GatherV2)
    .INPUT(x, Tensor)
    .INPUT(indices, Tensor)
    .INPUT(axis, Tensor)
    .OPTIONAL_INPUT(batch_dims, Tensor)
    .OUTPUT(y, Tensor)
    .ATTR(validate_indices, Bool, false)
    """
```

**Features**:

- Supports specifying an axis
- Supports batch_dims
- Closest to tf.gather of TensorFlow

**Applicability**: ★★★★★

- Can process simple gather operations
- Requires simplifying the complex semantics of stablehlo.gather into an axis-based gather

### 2. GatherV2D

```python
def GatherV2D(x: Tensor, indices: Tensor, *, axis: int = 0, batch_dims: int = 0):
    """
    REG_OP(GatherV2D)
    .INPUT(x, Tensor)
    .INPUT(indices, Tensor)
    .ATTR(axis, Int, 0)
    .ATTR(batch_dims, Int, 0)
    .OUTPUT(y, Tensor)
    """
```

**Features**:

- axis is an attribute instead of an input
- Other aspects are the same as GatherV2

**Applicability**: ★★★★☆

- Similar to GatherV2, but axis must be a compilation-time constant

### 3. GatherNd

```python
def GatherNd(x: Tensor, indices: Tensor):
    """
    REG_OP(GatherNd)
    .INPUT(x, Tensor)
    .INPUT(indices, Tensor)
    .OUTPUT(y, Tensor)
    """
```

**Features**:

- Supports multi-dimensional indices
- The last dimension of indices is the index vector

**Applicability**: ★★★☆☆

- Suitable for scenarios that require multi-dimensional indices
- But the semantics of stablehlo.gather are more complex

### 4. GatherElements

```python
def GatherElements(x: Tensor, indices: Tensor, *, dim: int = 0):
    """
    REG_OP(GatherElements)
    .INPUT(x, Tensor)
    .INPUT(indices, Tensor)
    .ATTR(dim, Int, 0)
    .OUTPUT(y, Tensor)
    """
```

**Features**:

- Gathers by element
- Similar to torch.gather of PyTorch

**Applicability**: ★★☆☆☆

- Not quite suitable for the semantics of stablehlo.gather

## Recommended Solutions

### Solution 1: Use GatherV2 (Recommended)

**Reasons**:

1. Closest to the semantics of stablehlo.gather
2. Supports batch_dims and can process batch dimensions
3. Highly flexible: axis can be a dynamic input

**Conversion strategy**:

For the user example:

```mlir
stablehlo.gather operand<151936x896>, indices<1x8x1>
  -> GatherV2(x=operand, indices=indices_squeezed, axis=0, batch_dims=0)
```

**Steps**:

1. Squeeze indices: `[1, 8, 1]` -> `[1, 8]`
2. Use GatherV2 with axis=0 and batch_dims=0
3. Result: `[1, 8, 896]`

### Solution 2: Combine Multiple Operations

If GatherV2 cannot fully match, combine multiple operations:

```mlir
// 1. Reshape indices
%indices_reshaped = reshape(%indices) : tensor<1x8x1xi32> -> tensor<1x8xi32>

// 2. Expand dims for operand
%operand_expanded = expand_dims(%operand, axis=0) : tensor<151936x896xf32> -> tensor<1x151936x896xf32>

// 3. GatherV2 with batch_dims
%gathered = GatherV2(%operand_expanded, %indices_reshaped, axis=1, batch_dims=1)

// 4. Squeeze if needed
%result = squeeze(%gathered) : tensor<1x8x896xf32>
```

## Problems of the Current Implementation

The current ConvertGatherOp implementation is too simple:

```cpp
class ConvertGatherOp : public OpConversionPattern<stablehlo::GatherOp> {
  LogicalResult matchAndRewrite(
      stablehlo::GatherOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const final {
    rewriter.replaceOpWithNewOp<GatherOp>(op, op.getType(),
                                          op.getOperand(),
                                          op.getStartIndices());
    return success();
  }
};
```

**Problems**:

1. dimension_numbers is not processed
2. slice_sizes is not processed
3. No appropriate Ascend Gather operation is selected
4. The AIR GatherOp definition is too simple and lacks necessary parameters

## Suggested Improvements

### 1. Extending the AIR GatherOp Definition

```td
def Air_GatherV2Op : Air_Op<"GatherV2", [Pure]> {
  let arguments = (ins
    Air_Tensor:$x,
    Air_Tensor:$indices,
    Air_Tensor:$axis,
    Optional<Air_Tensor>:$batch_dims
  );
  let results = (outs Air_Tensor);
}
```

### 2. Implementing ConvertGatherOp

```cpp
class ConvertGatherOp : public OpConversionPattern<stablehlo::GatherOp> {
  LogicalResult matchAndRewrite(
      stablehlo::GatherOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const final {

    auto dimensionNumbers = op.getDimensionNumbers();
    auto sliceSizes = op.getSliceSizes();

    // Analyze the parameters
    auto offsetDims = dimensionNumbers.getOffsetDims();
    auto collapsedSliceDims = dimensionNumbers.getCollapsedSliceDims();
    auto startIndexMap = dimensionNumbers.getStartIndexMap();
    auto indexVectorDim = dimensionNumbers.getIndexVectorDim();

    // Simple case: single-axis gather
    if (startIndexMap.size() == 1 &&
        collapsedSliceDims.size() == 1 &&
        collapsedSliceDims[0] == startIndexMap[0]) {

      // Use GatherV2
      int64_t axis = startIndexMap[0];

      // Create the axis constant
      auto axisType = RankedTensorType::get({}, rewriter.getI64Type());
      auto axisAttr = DenseIntElementsAttr::get(axisType, {axis});
      auto axisConst = rewriter.create<ConstantOp>(op.getLoc(), axisType, axisAttr);

      // Process indices (squeeze may be needed)
      Value indices = op.getStartIndices();
      if (indexVectorDim == static_cast<int64_t>(op.getStartIndices().getType().getRank()) - 1) {
        // Squeeze the last dimension
        auto indicesType = dyn_cast<RankedTensorType>(indices.getType());
        auto indicesShape = indicesType.getShape();
        SmallVector<int64_t> newShape(indicesShape.begin(), indicesShape.end() - 1);

        auto newIndicesType = RankedTensorType::get(newShape, indicesType.getElementType());
        auto shapeType = RankedTensorType::get({static_cast<int64_t>(newShape.size())}, rewriter.getI64Type());
        auto shapeAttr = DenseIntElementsAttr::get(shapeType, newShape);
        auto shapeConst = rewriter.create<ConstantOp>(op.getLoc(), shapeType, shapeAttr);

        indices = rewriter.create<ReshapeOp>(op.getLoc(), newIndicesType, indices, shapeConst,
                                             rewriter.getI64IntegerAttr(0),
                                             rewriter.getI64IntegerAttr(-1)).getResult();
      }

      // Create GatherV2
      rewriter.replaceOpWithNewOp<GatherV2Op>(op, op.getType(),
                                              op.getOperand(), indices,
                                              axisConst.getResult(), nullptr);
      return success();
    }

    // Complex case: a more complex conversion is required
    return rewriter.notifyMatchFailure(op, "Complex gather not yet supported");
  }
};
```

## Summary

1. **GatherV2 is recommended**: closest to the semantics of stablehlo.gather
2. **The AIR GatherOp definition needs to be extended**: add the necessary parameters
3. **More complex conversion logic needs to be implemented**: process dimension_numbers and slice_sizes
4. **Multiple operations may need to be combined**: for complex gather scenarios

## Next Steps

1. Add the GatherV2Op definition in mair_ops.td
2. Add the GatherV2 export logic in export_graphdef.cc
3. Implement the complete conversion logic of ConvertGatherOp
4. Add test cases to verify the conversion correctness
