"""Real-ESRGAN x2plus em blocos com contexto para páginas verticais."""
from functools import lru_cache
from pathlib import Path
from PIL import Image
from .paint import _decode_png_base64
import base64
import io


@lru_cache(maxsize=1)
def model():
    import torch
    from spandrel import ModelLoader
    path = Path(torch.hub.get_dir()) / "checkpoints/RealESRGAN_x2plus.pth"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
            str(path))
    net = ModelLoader().load_from_file(str(path))
    net.eval()
    return net


def upscale(data):
    import torch
    from torchvision.transforms.functional import to_tensor, to_pil_image
    image = _decode_png_base64(data["image"],"image").convert("RGB")
    out = Image.new("RGB", (image.width * 2, image.height * 2))
    with torch.inference_mode():
        net = model()
        for y in range(0, image.height, 384):
            for x in range(0, image.width, 384):
                w = min(384, image.width - x)
                h = min(384, image.height - y)
                tile = image.crop((max(0,x-24), max(0,y-24),
                                   min(x+w+24,image.width), min(y+h+24,image.height)))
                t = to_tensor(tile).unsqueeze(0)
                t = torch.nn.functional.pad(t, (0,tile.width%2,0,tile.height%2),mode="replicate")
                a,b = 2*min(x,24),2*min(y,24)
                enhanced = net(t)[0,:,b:b+2*h,a:a+2*w].clamp(0,1)
                out.paste(to_pil_image(enhanced), (2*x,2*y))
    buf = io.BytesIO()
    out.save(buf,"PNG")
    return {"image":base64.b64encode(buf.getvalue()).decode()}
