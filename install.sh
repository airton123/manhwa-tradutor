#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ocr_device="${1:-auto}"
translator="${2:-openrouter}"
case "$ocr_device" in auto|gpu|cpu) ;; *) echo "Uso: bash install.sh [auto|gpu|cpu]"; exit 2 ;; esac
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
install_ocr_gpu() {
  local cuda channel python_gpu
  cuda=$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: *\([0-9]*\.[0-9]*\).*/\1/p' | head -n1) || return 1
  channel=$(awk -v v="$cuda" 'BEGIN { split(v,a,"."); n=a[1]*100+a[2];
    if(n>=1300) print "cu130"; else if(n>=1209) print "cu129";
    else if(n>=1206) print "cu126"; else if(n>=1108) print "cu118"; else exit 1 }') || return 1
  echo "PaddleOCR GPU · driver CUDA $cuda · pacote $channel"
  python -m venv .venv-ocr-gpu || return 1
  python_gpu=.venv-ocr-gpu/bin/python
  "$python_gpu" -m pip install 'paddlepaddle-gpu==3.3.0' -i "https://www.paddlepaddle.org.cn/packages/stable/$channel/" || return 1
  "$python_gpu" -m pip install 'paddleocr>=3,<4' pillow || return 1
}
if [[ "$ocr_device" != cpu ]] && ! install_ocr_gpu; then
  echo "PaddleOCR GPU indisponível. Verifique o driver e o log de instalação."
  if [[ "$ocr_device" == gpu ]]; then exit 1; fi
  echo "O modo automático poderá usar a CPU."
fi
.venv-detector/bin/python -m pip install 'transformers>=4.48,<5' timm ultralytics spandrel
.venv-paint/bin/python -m pip install opencv-python-headless 'git+https://github.com/ideogram-oss/ideogram4.6.git'
paint_python=.venv-paint/bin/python
cuda_major=$("$paint_python" -c 'import torch; print((torch.version.cuda or "12").split(".")[0])')
case "$cuda_major" in
  13) ort='onnxruntime-gpu>=1.27,<2' ;;
  *)  ort='onnxruntime-gpu>=1.21,<1.27' ;;
esac
"$paint_python" -m pip install "$ort" 'onnx>=1.19,<2' huggingface_hub
if [[ "$translator" == hy-mt3 || "$translator" == hy-mt3-16bit ]]; then
  python -m venv --system-site-packages .venv-hymt
  .venv-hymt/bin/python -m pip install -U 'transformers>=5.6.0,<6' 'accelerate>=1.6' 'bitsandbytes>=0.46' sentencepiece
fi
echo "Instalado. Configure os segredos e execute manhwa services start."
