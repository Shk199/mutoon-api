كانز مان — حزمة الموارد (٢ من ٢)
=================================

دي الحزمة التانية من اتنين. بتتفك لوحدها، مفيش أي جمع.
نفس هيكل الفولدرات زي الأولى (`kanz-assets-hi/...`) — انسخ محتواها فوق
محتوى الأولى وهيتم دمج المجلدات عادي.

■ اللي في الحزمة دي

assets/polyhaven/tex/    أربع مجموعات خامات ٢٠٤٨×٢٠٤٨ (albedo + normal + arm لكل واحدة)

    painted_plaster_wall/
        → M["concrete"] في scripts/Play.gd → _make_materials()
          الخرسانة: الأرصفة، الحيطان، حواف الرصيف.

    painted_metal_shutter/
        → M["fac1"] → صاج مطلي: خزانات المصنع الأسطوانية.

    metal_plate/
        → M["fac5"] → صاج معدني: الأسطح والأجزاء المعدنية، وخزانات السطوح
          في وسط البلد.

    box_profile_metal_sheet/
        → M["fac18"] → صاج مموّج: واجهات مباني المصنع.

■ اللي في الحزمة الأولى (kanz-assets-hi-part1.zip)

    models/        الشخصية + موديلها الأصلي + العوائق
    assets/polyhaven/tex/clean_asphalt          الأسفلت (الطريق)
    assets/polyhaven/tex/concrete_pavement_02   الرصيف + رمل الصحراوي
    assets/polyhaven/tex/brick_wall_001         الطوب (الحي ووسط البلد)
    art/ui/ + art/tex/hazard_col.jpg            الواجهة
    sounds/        ١١ ملف صوت
    scripts/       ٦ سكريبتات
    Main.tscn + project.godot + سكريبتات بناء الشخصية

■ ملاحظات

1. الملفات دي خامات بس — مفيش موديلات ولا سكريبتات هنا، شوف الحزمة الأولى.
2. ملفات .import مش موجودة — Godot بيعملها أول استيراد.
3. البيلد بيستخدم مقاس 1024 للألوان و512 للـ normal والـ arm؛ اللي هنا ٢٠٤٨ كاملة.
