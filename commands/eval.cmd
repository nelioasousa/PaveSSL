@echo off
setlocal


if "%~2"=="" goto usage
if not "%~3"=="" goto usage

set "EXP_DIR=%~1"
set "CKP_KEY=%~2"


endlocal & (
    uv run classification -d "%EXP_DIR%" -k "%CKP_KEY%" --save-folder China_Drone_linear --eval-source China_Drone --eval-num-layers 1 --freeze -1 || exit /b
    uv run classification -d "%EXP_DIR%" -k "%CKP_KEY%" --save-folder China_MotorBike_linear --eval-source China_MotorBike --eval-num-layers 1 --freeze -1 || exit /b
    uv run classification -d "%EXP_DIR%" -k "%CKP_KEY%" --save-folder Japan_linear --eval-source Japan --eval-num-layers 1 --freeze -1 || exit /b
    uv run classification -d "%EXP_DIR%" -k "%CKP_KEY%" --save-folder Norway_linear --eval-source Norway --eval-num-layers 1 --freeze -1 || exit /b

    uv run classification -d "%EXP_DIR%" -k "%CKP_KEY%" --save-folder China_Drone --eval-source China_Drone --freeze -1 || exit /b
    uv run classification -d "%EXP_DIR%" -k "%CKP_KEY%" --save-folder China_MotorBike --eval-source China_MotorBike --freeze -1 || exit /b
    uv run classification -d "%EXP_DIR%" -k "%CKP_KEY%" --save-folder Japan --eval-source Japan --freeze -1 || exit /b
    uv run classification -d "%EXP_DIR%" -k "%CKP_KEY%" --save-folder Norway --eval-source Norway --freeze -1 || exit /b

    uv run classification -d "%EXP_DIR%" -k "%CKP_KEY%" --save-folder India_freeze --eval-source India --freeze -1 || exit /b
    uv run classification -d "%EXP_DIR%" -k "%CKP_KEY%" --save-folder India_tune --eval-source India || exit /b

    uv run classification -d "%EXP_DIR%" -k "%CKP_KEY%" --save-folder United_States_freeze --eval-source United_States --freeze -1 || exit /b
    uv run classification -d "%EXP_DIR%" -k "%CKP_KEY%" --save-folder United_States_tune --eval-source United_States || exit /b

    uv run classification --eval-source India --freeze 0 || exit /b
    uv run classification --eval-source United_States --freeze 0 || exit /b
)

exit /b 0


:usage
echo Usage: %~nx0 EXPERIMENT_DIR CHECKPOINT_KEY
exit /b 1
