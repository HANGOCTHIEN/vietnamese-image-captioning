$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
python -m streamlit run src/image_captioning/demo/app_social.py
