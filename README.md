# Open-Source 3D AI Web Avatar Pipeline (`TRELLIS.2` + `Blender 5.3` + `Three.js`)

Практический инженерный гайд и готовая сборка живого 3D-аватара AI-консультанта для веба за **0 ₽ облачных подписок** — с полным разбором всех тупиковых попыток, математикой очистки не-манифолдной `O-Voxel` сетки, гибридным репроекционным текстурингом `Front Pixel Match`, скелетным ригом и лёгким ES-модулем на Three.js.

Репозиторий сделан для разработчиков, которые ищут **реально рабочий бесплатный пайплайн 2D → 3D → Rig → WebGL** без пластикового нейрослопа, без «снеговиков» из процедурных примитивов `bpy` и без раздутых 70-мегабайтных `.glb`.

![Live 3D AI Coach Avatar Demo](./docs/images/10-live-browser-widget.png)

| Вход: 1 студийный референс (`BiRefNet` RGBA) | Выход `.glb`: Фронт (`28.7k` tris, `2.32 МБ`) | Ракурс 3/4 (гибрид 2D + 3D альбедо) | Скелетный поворот головы (`NeckBone` + `HeadBone`) |
|---|---|---|---|
| ![Input Cutout](./assets/coach-front-rgba.png) | ![Final Front](./docs/images/07-final-front.png) | ![Final 3/4](./docs/images/08-final-3q.png) | ![Skeletal Head Turn](./docs/images/09-final-headturn-rig.png) |

---

## Зачем этот гайд (коротко о главном инсайте)

Если попробовать сгенерировать органического 3D-персонажа чистым Python-скриптом `bpy` через LLM, получится «снеговик из шариков и трубок» (см. Попытку 1). Если же просто взять сырой `.glb` из `TRELLIS.2` или `Hunyuan3D` и кинуть в Blender `Decimate` / `Voxel Remesh`, вы получите либо `67 МБ` сетку с чёрной сыпью на швах, либо чёрные вывернутые треугольники из-за внутренних стенок `O-Voxel`, либо «оплавленный воск» вместо прядей волос и глаз.

Рабочая производственная архитектура выглядит так:

```mermaid
flowchart LR
    A["1. Студийный 2D-референс + BiRefNet (1024px RGBA)"] --> B["2. TRELLIS.2 (O-Voxel 512³ / 1024³ PBR)"]
    B --> C["3. meshoptimizer / gltfpack QEM (2.44M -> 42.5k tris без старых UV)"]
    C --> D["4. Blender 5.3: BVH Sky-Cull + Pinhole Fill + 42° Split Normals"]
    D --> E["5. Перспективный Front Pixel Match + 3D KDTree Albedo (2048px WebP)"]
    E --> F["6. 4-костный риг + Three.js ES-модуль (0 мс LCP постер + фолбэки)"]
```

---

## Быстрый старт (работает офлайн сразу после `git clone`)

Репозиторий весит **~9 МБ** и полностью автономен: в него уже включены готовый бандл `dist/`, QEM-сетка `source/trellis_512_qem.glb` (`499 КБ`) и портативный кэш 3D-цвета мастера `source/trellis_512_color_cloud.npz` (`1.68 МБ`), поэтому пересборка в Blender работает **без скачивания 67-мегабайтного сырого мастера**.

### 1. Запустить демо-витрину с живым 3D-аватаром
```powershell
python -m http.server 8765 --bind 127.0.0.1 --directory dist
```
Откройте `http://127.0.0.1:8765` — сверху есть QA-бар для переключения всех 6 состояний (`idle`, `listening`, `thinking`, `guiding`, `confirmed`, `error`), режима `3D .glb / Poster Fallback` и подключения любого OpenAI-совместимого LLM-эндпоинта.

### 2. Пересобрать `.glb`, риг и прозрачный постер в Blender 5.3 (~20 сек)
```powershell
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background --python source\process_trellis_master.py
```

---

## Подробная документация и история попыток

1. **[`docs/ENGINEERING_LOG.md`](./docs/ENGINEERING_LOG.md)** — **честный инженерный разбор всех 5 попыток со скриншотами каждой итерации**:
   - *Попытка 1:* почему процедурный `bpy` работает для hard-surface, но превращает лицо в «снеговика».
   - *Инфра-грабли:* зависание Windows OpenSSH через VPN из-за `IPQoS=throughput`, экранирование PowerShell 5.1 и `fp16` нюансы `BiRefNet`.
   - *Попытка 2:* почему стандартный `remove_doubles` + `Decimate` + `normals_make_consistent` ломает сетки `TRELLIS.2` `O-Voxel`.
   - *Попытка 3:* почему `Solidify + Voxel Remesh` убирает чёрные осколки ценой «оплавления» лица и шнурков.
   - *Попытка 4:* как двумя 2-секундными контрольными рендерами (`clay` vs `flat`) изолировали shadow-terminator выворот вершинных нормалей на внутренних перегородках `O-Voxel` и микро-проколы (`pinholes`).
   - *Попытка 5 (финал):* полный алгоритм очистки внешней оболочки, конусных split-нормалей `42°`, перспективной автокалибровки `Front Pixel Match` (`D = 2.15`) и 4-костного рига.
2. **[`docs/RESEARCH_AND_SOURCES.md`](./docs/RESEARCH_AND_SOURCES.md)** — **откуда брали инфу**: все open-source репозитории, статьи, видео-разборы, лицензии и UX-референсы (`microsoft/TRELLIS.2`, `AssetFurnace`, `TRELLIS-Studio`, `BiRefNet`, `meshoptimizer`, `UniRig` / `SkinTokens`, `Hunyuan3D-2.1`, гайды по Blender 5.3 Python и веб-маскотам).
3. **[`PIPELINE.md`](./PIPELINE.md)** — команды полного прогона с нуля на своей GPU (`RTX 3090 24 GB` или через бесплатный Hugging Face Space) + JSON-контракт интеграции виджета с LLM API.
4. **[`AGENTS.md`](./AGENTS.md)** — правила и геометрические инварианты проекта для AI-агентов (Antigravity / Codex / Claude Code).

---

## Структура репозитория

```text
.
├── assets/
│   ├── coach-front-ref.jpg              # Исходный студийный фронтальный референс
│   ├── coach-front-rgba.png             # Вырез 1024x1024 RGBA (ZhengPeng7/BiRefNet)
│   └── coach-turnaround.jpg             # 3-view концепт-лист персонажа
├── dist/
│   ├── coach-avatar.glb                 # Веб-готовый 3D-ассет (28.7k tris, 2048px WebP, 4 кости, 2.32 МБ)
│   ├── coach-avatar-poster.png          # Прозрачный Cycles-постер (0 мс LCP + fallback)
│   ├── coach-avatar-widget.js           # Автономный Three.js r170 ES-модуль (CoachAvatarWidget)
│   ├── index.html                       # Демо-витрина экипировки + QA-панель состояний
│   └── styles.css                       # Стили витрины и гранж-бейджа аватара
├── docs/
│   ├── ENGINEERING_LOG.md               # Полная история попыток, багов, контрольных тестов и решений
│   ├── RESEARCH_AND_SOURCES.md          # Ссылки на исследования, статьи, репо и референсы
│   └── images/                          # Визуальная хронология от Попытки 1 до финала
├── source/
│   ├── process_trellis_master.py        # Боевой скрипт Blender 5.3 (очистка O-Voxel, Pixel Match, риг)
│   ├── trellis_512_qem.glb              # QEM-упрощённая сетка (gltfpack 1.3, 42.5k tris)
│   ├── trellis_512_color_cloud.npz      # Портативный кэш 3D-цвета мастера (300k точек, 1.68 МБ)
│   ├── build_procedural_bust.py         # Архив Попытки 1 (процедурный bpy-генератор для сравнения)
│   └── optimize_and_rig_glb.py          # Утилита быстрой обвязки внешних watertight .glb
├── AGENTS.md
├── LICENSE
├── PIPELINE.md
└── README.md
```

---

## Roadmap (что шлифовать дальше)

- [ ] **Живое моргание и мимика (`Shape Keys`):** процедурная генерация морф-таргетов `blink`, `brow_up`, `smile` в `process_trellis_master.py` по координатам глаз/бровей/рта из `UVMap_FrontProj` и управление `morphTargetInfluences` в `coach-avatar-widget.js`.
- [ ] **Каскадный мастер `1024³`:** прогон `trellis-1024_cascade-pbr` для максимального микро-рельефа на швах капюшона и затылке.
- [ ] **Сверхлёгкий мобильный профиль (`< 800 КБ`):** экспорт `--tex-size 1024` + сжатие буферов через `EXT_meshopt_compression` (`MeshoptDecoder`).

## Лицензия

Код, скрипты и документация распространяются под лицензией [MIT](./LICENSE).
