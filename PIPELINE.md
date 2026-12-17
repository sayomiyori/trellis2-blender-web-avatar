# Воспроизводимый 3D-пайплайн: от 2D-референса до веб-виджета Three.js

Пошаговая инструкция запуска всего стека (`BiRefNet` → `TRELLIS.2` → `gltfpack` QEM → `Blender 5.3` → `Three.js`) на локальном/удалённом GPU-воркере (24 GB VRAM) или с `0 GB` локального VRAM через бесплатный Hugging Face Space.

---

## 1. Локальный запуск готового демо и офлайн-пересборка

```powershell
# 1) Поднять локальный стенд витрины
python -m http.server 8765 --bind 127.0.0.1 --directory dist
# Открыть в браузере: http://127.0.0.1:8765

# 2) Офлайн-пересборка .glb и постера в Blender 5.3 (использует source/trellis_512_color_cloud.npz)
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background --python "source\process_trellis_master.py"
```

---

## 2. Генерация нового 3D-мастера с нуля

### Шаг 2.1. Чистый альфа-вырез референса (`ZhengPeng7/BiRefNet`)
На входе нужен фронтальный бюст с мягким студийным светом без жёстких падающих теней (`assets/coach-front-ref.jpg`) -> на выходе `1024x1024` RGBA (`assets/coach-front-rgba.png`).

```python
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation

model = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet", trust_remote_code=True)
model.to("cuda").eval().half()

img = Image.open("assets/coach-front-ref.jpg").convert("RGB")
tfm = transforms.Compose([
    transforms.Resize((1024, 1024)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
inp = tfm(img).unsqueeze(0).to("cuda").half()
with torch.no_grad():
    alpha = model(inp)[-1].sigmoid().cpu()[0, 0]

mask = transforms.ToPILImage()(alpha.float()).resize(img.size, Image.BICUBIC)
out = img.copy()
out.putalpha(mask)
out.resize((1024, 1024), Image.LANCZOS).save("assets/coach-front-rgba.png")
```

### Шаг 2.2. Синтез `TRELLIS.2` мастера (два бесплатных способа)

- **Способ А (свой/удалённый GPU 24 GB с ComfyUI + `TRELLIS.2`):**
  - Быстрый профиль `trellis-512-pbr` (~2.5 мин на RTX 3090, `~2.4M` tris).
  - Каскадный профиль высокой детализации `trellis-1024_cascade-pbr` (~12.5 мин на RTX 3090, `~10M` tris).
  - *Совет для мульти-GPU сервера:* запускайте воркер строго на выделенной свободной карте (`CUDA_VISIBLE_DEVICES=1`) и гасите процесс после выгрузки `.glb`, чтобы не держать VRAM занятой. При работе по SSH из Windows поверх VPN добавляйте `-n -T -o IPQoS=none`, чтобы избежать зависания stdout из-за DSCP `IPQoS=throughput`.
- **Способ Б (0 GB локального VRAM):**
  - Отправить `assets/coach-front-rgba.png` в официальный бесплатный Hugging Face Space [`microsoft/TRELLIS.2`](https://huggingface.co/spaces/microsoft/TRELLIS.2) (через UI или `gradio_client`) и скачать сырой `.glb` в `source/trellis_512_master.glb`.

### Шаг 2.3. Чистая QEM-децимация геометрии через `gltfpack 1.3` (`meshoptimizer`)

Перед запуском `gltfpack` нужно убрать старый атрибут `TEXCOORD_0` из JSON-чанка сырого `.glb`, чтобы тысячи мелких `xatlas` UV-швов не блокировали схлопывание рёбер:

```python
import json, struct

with open("source/trellis_512_master.glb", "rb") as f:
    magic, ver, _ = struct.unpack("<III", f.read(12))
    jlen, jtype = struct.unpack("<II", f.read(8))
    j = json.loads(f.read(jlen).decode("utf-8"))
    bin_chunk = f.read()

for m in j["meshes"]:
    for prim in m["primitives"]:
        prim["attributes"].pop("TEXCOORD_0", None)
        prim.pop("material", None)
for k in ("materials", "textures", "images"):
    j.pop(k, None)

jb = json.dumps(j).encode("utf-8")
jb += b" " * ((4 - len(jb) % 4) % 4)
with open("source/no_uv_tmp.glb", "wb") as f:
    f.write(struct.pack("<III", magic, ver, 20 + len(jb) + len(bin_chunk)))
    f.write(struct.pack("<II", len(jb), jtype))
    f.write(jb)
    f.write(bin_chunk)
```

Затем выполнить квадриковую децимацию Гарланда-Хекберта (`~1.2 сек` на CPU):

```bash
gltfpack -i source/no_uv_tmp.glb -o source/trellis_512_qem.glb -si 0.018 -se 0.25 -sp -noq -v
```
*(Для 10M-треугольного `1024_cascade` мастера используйте `-si 0.0045`.)*

### Шаг 2.4. Очистка оболочки, `Front Pixel Match` бейк и скелетный риг в Blender 5.3

```powershell
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background --python "source\process_trellis_master.py" -- --input "source\trellis_512_master.glb" --qem-mesh "source\trellis_512_qem.glb"
```

---

## 3. JSON-контракт интеграции виджета с LLM-бэкендом

`CoachAvatarWidget` (`dist/coach-avatar-widget.js`) принимает прямой JSON-объект либо стандартный OpenAI-совместимый ответ `choices[0].message.content` со строкой JSON:

```json
{
  "reply": "Для веса 78 кг на спарринги берите 14–16 oz — открыл размерную сетку и подсветил модель Crimson Spar.",
  "avatar_state": "guiding",
  "ui_action": {
    "type": "open_size_chart",
    "target": "#gloves-size-modal",
    "highlight": "#prod-gloves"
  }
}
```

- Допустимые `avatar_state`: `idle`, `listening`, `thinking`, `guiding`, `confirmed`, `error`.
- Допустимые `ui_action.type`: `open_size_chart`, `filter_category`, `scroll_to`, `highlight`, `none`.
