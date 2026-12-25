كانز مان — حزمة الموارد (١ من ٢)
=================================

دي الحزمة الأولى من اتنين. كل واحدة بتتفك لوحدها، ومفيش أي جمع.
نفس هيكل الفولدرات في الاتنين (`kanz-assets-hi/...`) — لو حبيت تدمجهم،
انسخ محتوى التانية فوق الأولى وهيتم دمج المجلدات عادي.

■ اللي في الحزمة دي

models/            كل الموديلات
    char/mascot.glb            الشخصية النهائية (ميش واحد + هيكل + 8 أنيميشنات)
    char/mascot_1.png          تكستشر مساعد
    char/runner2.glb           الموديل اللي build_mascot2.py بيبني منه
    hero/                      موديل الشخصية الأصلي (gltf + bin + تكستشر + خامة)
    props/                     billboard + bus-stop-shelter + road-barrier
                               (كل واحد مع تكستشراته وخاماته)
assets/polyhaven/tex/
    clean_asphalt/             الأسفلت            → M["asphalt"] سطح الطريق
    concrete_pavement_02/      الرصيف + الرمل      → M["paving"] و M["sand"]
    brick_wall_001/            الطوب              → M["brick"] و M["fac21"]
art/ui/           ٣٦ صورة واجهة مستخدمة فعلاً (اللوجو، أسماء المراحل، النجوم، القلوب…)
art/tex/hazard_col.jpg        شريط التحذير → M["hazard"]
sounds/           ١١ ملف: الموسيقى الأصلية + ١٠ مؤثرات
scripts/          ٦ سكريبتات: Play, Main, Stages, GS, Boot, HeroKit
Main.tscn         مشهد البداية
project.godot     إعدادات المشروع (الريندرر، stretch، ضغط التكستشر)
build_mascot.py   بناء الشخصية — النسخة الأولى
build_mascot2.py  بناء mascot.glb الحالي
README.txt        الملف ده

كل الخامات هنا 2048×2048 (albedo + normal + arm).

■ اللي في الحزمة التانية (kanz-assets-hi-part2.zip)

باقي مجموعات الخامات ٢٠٤٨:
    painted_plaster_wall/      محارة وخرسانة  → M["concrete"]
    painted_metal_shutter/     صاج مطلي       → M["fac1"] خزانات المصنع
    metal_plate/               صاج معدني      → M["fac5"]
    box_profile_metal_sheet/   صاج مموّج      → M["fac18"] واجهات المصنع

■ ملاحظات مهمة

1. الوحش (علبة الكانز) والمباني والأسوار والشجر والكثبان والصخور **مش موديلات**.
   كلهم بيتبنوا بالكود في scripts/Play.gd:
     _build_chaser()  الوحش      _build_strip()  المباني والشجر والكثبان
     _tree() _cyl() _sph()       أدوات الشجر والأسطوانات والكرات
2. أنيميشن الشخصية اسمه بعد الاستيراد `Jog_Fwd` (Godot 4 بيشيل `_Loop`).
3. ملفات .import مش موجودة — Godot بيعملها أول استيراد.
4. المؤثرات الصوتية mono 22kHz (النسخ الأصلية مش موجودة)؛ الموسيقى أصلية ستيريو.
5. إعدادات مطلوبة: Renderer Mobile أو gl_compatibility، Import ETC2/ASTC مفعّل،
   Display > Stretch: canvas_items + expand.
