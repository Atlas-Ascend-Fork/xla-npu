# Security Statement

## Recommendations for the Running User

For security reasons, it is recommended that you do not use administrator accounts such as root to run any command. Follow the principle of least privilege.

## File Permission Control

- It is recommended that you set the running system umask value to 0027 or a higher value on hosts (including the host machine) and in containers, ensuring that the default maximum permission of a new folder is 750 and that of a new file is 640.
- It is recommended that you take security measures such as permission control for sensitive content, including personal privacy data, commercial assets, source files and various files saved during operator development. Examples include the permission control of the installation directory of this project and the permission control of input public data files. For the recommended permission settings, refer to [A - Recommended Maximum Permissions of Files (Folders) in Various Scenarios](#a-recommended-maximum-permissions-of-files-folders-in-various-scenarios).
- You need to properly control permissions during installation and usage. Set permissions by referring to the file permission reference in [A - Recommended Maximum Permissions of Files (Folders) in Various Scenarios](#a-recommended-maximum-permissions-of-files-folders-in-various-scenarios).

## Build Security Statement

When you compile and install this project from source code, you need to perform the compilation yourself. The compilation process generates some intermediate files. After the compilation is complete, properly control the permissions of the intermediate files to ensure file security.

## Runtime Security Statement

The process exits and prints error information when a runtime error occurs. It is recommended that you locate the specific error cause based on the error message.

## Public Network Address Statement

The public network addresses contained in the code of this project are as follows:

| Type | File Name | Public URL | Description |
| :------------: | :----------: | :----------------------------------------------------------- | :---------------------------------------- |
| Dependency | build/build.sh | <https://mirrors.huaweicloud.com/openjdk> | Downloads JDK 21 as a compilation dependency |
| Dependency | build/build.sh | <https://mirrors.huaweicloud.com/bazel> | Downloads Bazel 7.7.0 as a compilation dependency |
| Dependency | build/build.sh | <https://gitcode.com/GitHub_Trending/xl/xla.git> | Pulls the XLA source code as a compilation dependency |
| Dependency | build/build.sh | <https://mirrors.huaweicloud.com/repository/pypi/simple> | The pip mirror source used for installing Python dependencies |

## Vulnerability Handling Mechanism

[Vulnerability management](https://gitcode.com/cann/community/blob/master/security/security.md)

## Appendix

### A-Recommended Maximum Permissions of Files (Folders) in Various Scenarios

| Type           | Maximum Linux Permission Reference |
| -------------- | ---------------  |
| User home directory                        |   750 (rwxr-x---)            |
| Program files (including script files, library files and so on)       |   550 (r-xr-x---)             |
| Program file directory                      |   550 (r-xr-x---)            |
| Configuration file                          |  640 (rw-r-----)             |
| Configuration file directory                      |   750 (rwxr-x---)            |
| Log files (recording completed or archived)        |  440 (r--r-----)             |
| Log files (being recorded)                |    640 (rw-r-----)           |
| Log file directory                      |   750 (rwxr-x---)            |
| Debug files                         |  640 (rw-r-----)         |
| Debug file directory                     |   750 (rwxr-x---)  |
| Temporary file directory                      |   750 (rwxr-x---)   |
| Maintenance and upgrade file directory                  |   770 (rwxrwx---)    |
| Service data files                      |   640 (rw-r-----)    |
| Service data file directory                  |   750 (rwxr-x---)      |
| Directories of key components, private keys, certificates and ciphertext files    |  700 (rwx------)      |
| Key components, private keys, certificates and encrypted ciphertext        | 600 (rw-------)      |
| Encryption/decryption APIs and scripts            |   500 (r-x------)        |
