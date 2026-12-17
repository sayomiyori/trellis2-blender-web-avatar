# Исследование, источники и референсы (Open-Source 3D + Web Mascots 2026)

Подборка всех репозиториев, инженерных разборов, статей и UX-паттернов, на базе которых спроектирован этот пайплайн.

---

## 1. Open-Weights 3D Foundation модели (Image-to-3D)

### 1.1. Microsoft `TRELLIS.2-4B` (ядро генерации 3D-геометрии и PBR)
- **Репозиторий:** https://github.com/microsoft/TRELLIS.2
- **Бесплатный официальный Space:** https://huggingface.co/spaces/microsoft/TRELLIS.2
- **Лицензия:** `MIT` (чистая коммерческая лицензия без региональных ограничений).
- **Ключевые детали:**
  - Представление **O-Voxel (Flexible Dual Grid)** (`512³`, `1024³ cascade`, `1536³ cascade`) с прямой генерацией PBR-каналов (`BaseColor`, `Roughness`, `Metallic`, `Opacity`).
  - В отличие от классических SDF/Marching-Cubes сеток уверенно сохраняет тонкие открытые детали (хвост повязки за ухом, шнурки худи, воротник, острые пряди волос).
  - Инженерный нюанс `O-Voxel`: внутри меша остаются внутренние перегородки ячеек и T-стыки, которые требуют предварительной QEM-децимации без старых UV (`gltfpack`) + фильтрации по видимости неба (`BVHTree`) и конусных split-нормалей (`42°`).

### 1.2. `AssetFurnace` (`Bingeljell/image-to-3dlab`) — техника `Front + Back Pixel Match`
- **Репозиторий:** https://github.com/Bingeljell/image-to-3dlab (`Apache-2.0`)
- **Инженерная статья с разбором пайплайна:** https://assetfurnace.com/blog/how-to-use-assetfurnace
- **Что позаимствовали и развили:**
  - **Приём `Front Pixel Match`:** воксельный/мультивью текстуринг неизбежно теряет микро-резкость глаз, бликов зрачков и бровей. Репроекция исходного студийного 2D-референса (`1024x1024`) на фронтальную видимую полусферу меша с мягким переходом по нормали и проверкой самозатенения возвращает 100% студийной чёткости лица, сохраняя честный 3D-объём и боковые/задние текстуры от `TRELLIS.2`.
  - Наше улучшение в [`source/process_trellis_master.py`](../source/process_trellis_master.py): автоматический субпиксельный подбор **перспективного расстояния камеры `D`** (`fit_perspective_front_projection`), убирающий вертикальный параллакс между выступающим носом/грудью и глазницами/шеей.
  - Правило подготовки входного 2D-референса: мягкий рассеянный студийный свет без падающих теней и однотонный светлый фон (`#F5F5F5`).

### 1.3. `TRELLIS-Studio` (`yoslo59/TRELLIS-Studio`)
- **Репозиторий:** https://github.com/yoslo59/TRELLIS-Studio
- **Видео-разбор графа от 1 картинки до рига и рендера в Blender:** https://www.youtube.com/watch?v=xMg7co4HIB0
- **Чем интересен:** готовая локальная студия под Windows со встроенным MCP-сервером, `TRELLIS.2` и `UniRig`.

### 1.4. `ZhengPeng7/BiRefNet` (точная альфа-сегментация перед 3D)
- **Репозиторий / веса:** https://github.com/ZhengPeng7/BiRefNet · https://huggingface.co/ZhengPeng7/BiRefNet (`MIT`)
- **Роль в пайплайне:** чистый вырез силуэта `1024x1024` RGBA без белой бахромы на волосах и шнурках худи.

### 1.5. `Tencent/Hunyuan3D-2` (`Hunyuan3D-2.1`) — альтернатива для 10–12 GB VRAM
- **Репозиторий:** https://github.com/Tencent/Hunyuan3D-2
- **Сравнение:** двухстадийная схема `Hunyuan3D-DiT` (строго герметичная watertight-геометрия) + `Hunyuan3D-Paint-v2-1`. Хорошо подходит для машин с 12 GB VRAM, но имеет региональную оговорку в Tencent Community License (ограничения для коммерции в ЕС/UK/Южной Корее), тогда как `TRELLIS.2` распространяется под чистой `MIT`.

---

## 2. Децимация, процедурный Blender 5.3 и риггинг

### 2.1. `zeux/meshoptimizer` (`gltfpack 1.3`)
- **Репозиторий:** https://github.com/zeux/meshoptimizer (`MIT`)
- **Роль в пайплайне:** квадриковая QEM-децимация Гарланда-Хекберта (`-si 0.018 -se 0.25 -sp -noq`) после очистки старого `TEXCOORD_0`. Сжимает `2.44M` треугольников в `42.5k` за `1.2 сек` на CPU без оплавления острых деталей.

### 2.2. `UniRig` / `SkinTokens` vs аналитический 4-костный риг для бюстов
- **Репозитории VAST AI Research:**
  - https://github.com/VAST-AI-Research/UniRig
  - https://github.com/VAST-AI-Research/SkinTokens
- **Практический вывод:** нейросетевые авто-риггеры заточены под полноростовых двуногих персонажей. Для настольного бюста на пьедестале аналитическая 4-костная цепь `BaseBone -> ChestBone -> NeckBone -> HeadBone` с `smoothstep`-градиентом весов по высоте `Z` проще, легче и гарантирует на 100% неподвижное основание.

### 2.3. Связка LLM-агентов с Blender 5.3 и MCP
- **Tamis — *Making guns in Blender with LLM agents* (декабрь 2026):**
  - https://tomaytotomato.com/making-guns-in-blender/
  - Чёткая граница применимости `bpy`-генерации: модульный hard-surface строится кодом через декомпозицию и визуальный цикл `Render -> Critique -> Diff`, а органика делегируется 3D-генераторам.
- **Blender 5.3 Python Lookdev & Smart Materials:**
  - https://dev.to/polyforgeworks/how-to-build-substance-style-smart-layers-edge-wear-masks-in-blender-53-with-python-43gd — настройка матовой винилово-тканевой шероховатости (`Roughness = 0.74`, `Specular IOR Level = 0.28`) и нюансы API Blender 5.3 (`image_settings.media_type = 'IMAGE'`).
- **Blender MCP интеграции:**
  - https://github.com/ahujasid/blender-mcp
  - https://dev.to/ovulab/tell-blender-what-to-build-a-free-addon-puts-an-ai-assistant-inside-your-3d-scene-11kk

---

## 3. Веб-интерактив, UX State Machine и Core Web Vitals

- **[Rive Marketplace](https://rive.app/marketplace)** — референсы плавного `pointer-tracking` головы/взгляда и переходов состояний маскотов (реализовано нами бесплатно на чистом Three.js через экспоненциальный демпфер `1 - exp(-7.5 * dt)` без платной подписки Rive).
- **[LottieFiles (`dotLottie`)](https://lottiefiles.com)** и **[21st.dev](https://21st.dev)** — паттерны микро-состояний AI-ассистентов (`idle`, `listening`, `thinking`, `guiding`, `confirmed`, `error`).
- **Open-source примеры лёгких веб-маскотов с фолбэками доступности:**
  - https://github.com/therealsaad/farm/pull/28 — синхронизация состояний аватара со стримингом/ответом ассистента + `prefers-reduced-motion`.
  - https://github.com/buide03/LMS/pull/115 — компактный угловой док без перекрытия основного контента страницы.
