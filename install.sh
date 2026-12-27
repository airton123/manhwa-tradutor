#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -f /usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf ]]; then
  apt-get update -qq
  apt-get install -y fonts-dejavu-core
fi
python -m pip install -e .
for service in ocr detector paint; do
  envdir=".venv-$service"
  python -m venv --system-site-packages "$envdir"
  "$envdir/bin/python" -m pip install fastapi uvicorn 'pillow>=10' requests
done
.venv-ocr/bin/python -m pip install 'paddlepaddle>=3,<4' 'paddleocr>=3,<4'
.venv-detector/bin/python -m pip install 'transformers>=4.48,<5' timm ultralytics spandrel
.venv-paint/bin/python -m pip install opencv-python-headless 'git+https://github.com/ideogram-oss/ideogram4.6.git'
echo "Instalado. Configure os segredos e execute manhwa services start."
