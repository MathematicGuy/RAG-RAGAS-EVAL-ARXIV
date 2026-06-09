# Pytest Temp Permission Error

## Error Name

`PYTEST_TEMP_PERMISSION_ERROR`

## Symptom

Running `pytest tests/ -v` in the `vin` conda environment failed during fixture setup:

```text
PermissionError: [WinError 5] Access is denied:
C:\Users\ACER\AppData\Local\Temp\pytest-of-ACER
```

## Root Cause

Pytest attempted to create numbered temporary directories under the user temp root. In the managed execution environment that path is not writable, while the repository workspace and `D:\tmp` are writable.

## Verified Solution

Configure pytest to use a workspace-local base temp directory with:

```text
addopts = --basetemp=.pytest_tmp
```

This keeps temporary test files inside the writable workspace and avoids relying on `C:\Users\ACER\AppData\Local\Temp`.

## Paths To Avoid

- Do not retry the full suite without changing pytest's temp base.
- Do not request broad filesystem access just to create pytest temp files.
