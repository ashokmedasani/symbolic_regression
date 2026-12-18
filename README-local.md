# Run locally on Windows

Double-click `start-local.cmd` to open JupyterLab, then open `Code/Symbolic Rgegression.ipynb` and run the cells in order.

This notebook was first built in Google Colab and keeps its Colab results. It reads data through an upload widget; for local runs you can set the file path directly in the data cell.

## Environment setup (if needed)

Run these commands in PowerShell from this project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

No PowerShell environment activation is necessary. In VS Code, select `.venv\Scripts\python.exe` as the notebook kernel.

## Dataset and training

The local notebook defaults to `Data/symbolic_regression_test_data_1.xlsx`. Change `DATA_PATH` in the notebook to select another CSV or XLSX file. Set `FEATURE_COLUMNS` and `TARGET_COLUMN` beside the file path. The default dataset uses predictors `X`, `Y`, `Z` and target `A`. The other file, `symbolic_regression_blind_test.xlsx`, uses predictors `X1` through `X5` and target `A`; update the column list if you intentionally train with that file. Keep a dataset intended for blind evaluation separate from training.

The first PySR import downloads and configures Julia and requires internet access. This may take several minutes. See https://ai.damtp.cam.ac.uk/pysr/ for installation details.

The existing model settings are preserved: 500 iterations, serial execution, and a fixed seed. Training can take substantial time. Start with a smaller `niterations` value for a quick trial, then restore 500 for your research run. PySR saves run artifacts relative to the notebook working directory.
