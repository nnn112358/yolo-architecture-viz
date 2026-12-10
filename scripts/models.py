"""全 16 モデルの構成・カラム配置・ナビゲーション定義（単一ソース）。"""

# 各モデルのレイアウト・メタデータ定義（23 層系: v8/v9、24 層系: v10/11/26、22 層系: v12 他）
_COL24 = [0]*11 + [1]*6 + [2]*6 + [3]
_ROW24 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 7, 6, 5, 4, 3, 2, 3, 5, 6, 7, 9, 10, 4]
_COLS24 = ["BACKBONE (L0–L10)", "NECK · FPN 上向き (L11–L16)", "NECK · PAN 下向き (L17–L22)", "HEAD (L23)"]
_ROLES24 = {
    "4": "P3 として L15 でも使う", "6": "P4 として L12 でも使う", "10": "P5 として L21 でも使う", "13": "N4 として L18 でも使う",
    "16": "小さい物体用（80×80）として Detect へ", "19": "中くらいの物体用（40×40）として Detect へ", "22": "大きい物体用（20×20）として Detect へ",
}

_COL23 = [0]*10 + [1]*6 + [2]*6 + [3]
_ROW23 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 7, 6, 5, 4, 3, 2, 3, 5, 6, 7, 8, 9, 4]
_COLS23 = ["BACKBONE (L0–L9)", "NECK · FPN 上向き (L10–L15)", "NECK · PAN 下向き (L16–L21)", "HEAD (L22)"]
_ROLES23 = {
    "4": "P3 として L14 でも使う", "6": "P4 として L11 でも使う", "9": "P5 として L20 でも使う", "12": "N4 として L17 でも使う",
    "15": "小さい物体用（80×80）として Detect へ", "18": "中くらいの物体用（40×40）として Detect へ", "21": "大きい物体用（20×20）として Detect へ",
}

_COL22 = [0]*9 + [1]*6 + [2]*6 + [3]
_ROW22 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 7, 6, 5, 4, 3, 2, 3, 5, 6, 7, 8, 9, 4]
_COLS22 = ["BACKBONE (L0–L8)", "NECK · FPN 上向き (L9–L14)", "NECK · PAN 下向き (L15–L20)", "HEAD (L21)"]
_ROLES22 = {
    "4": "P3 として L13 でも使う", "6": "P4 として L10 でも使う", "8": "P5 として L19 でも使う", "11": "N4 として L16 でも使う",
    "14": "小さい物体用（80×80）として Detect へ", "17": "中くらいの物体用（40×40）として Detect へ", "20": "大きい物体用（20×20）として Detect へ",
}

_COL10_CLS = [0]*9 + [1]
_ROW10_CLS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 4]
_COLS10_CLS = ["BACKBONE (L0–L8)", "HEAD (L9)"]
_ROLES10_CLS = {"8": "最終特徴 (1,256,7,7) を Classify Head へ"}

_COL11_CLS = [0]*10 + [1]
_ROW11_CLS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 4]
_COLS11_CLS = ["BACKBONE (L0–L9)", "HEAD (L10)"]
_ROLES11_CLS = {"9": "最終特徴 (1,256,7,7) を Classify Head へ"}

_COL25_V5 = [0]*10 + [1]*8 + [2]*6 + [3]
_ROW25_V5 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 8, 7, 6, 5, 4, 3, 2, 3, 5, 6, 7, 8, 9, 5]
_COLS25_V5 = ["BACKBONE (L0–L9)", "NECK · FPN 上向き (L10–L17)", "NECK · PAN 下向き (L18–L23)", "HEAD (L24)"]
_ROLES25_V5 = {
    "4": "P3 として L16 でも使う", "6": "P4 として L12 でも使う", "10": "P5 として L22 でも使う", "14": "N4 として L19 でも使う",
    "17": "小さい物体用（80×80）として Detect へ", "20": "中くらいの物体用（40×40）として Detect へ", "23": "大きい物体用（20×20）として Detect へ",
}

_COL21_V3T = [0]*14 + [1]*6 + [2]
_ROW21_V3T = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 12, 11, 9, 7, 6, 5, 8]
_COLS21_V3T = ["BACKBONE · Darknet-Tiny (L0–L13)", "NECK · 2-Scale FPN (L14–L19)", "HEAD (L20)"]
_ROLES21_V3T = {
    "8": "P4 (40×40) として L18 でも使う", "13": "P5 (20×20) から L14・L16 へ分岐",
    "15": "大きい物体用（20×20）として Detect へ", "19": "中くらいの物体用（40×40）として Detect へ",
}

_COL18_SEM = [0]*11 + [1]*6 + [2]
_ROW18_SEM = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 7, 6, 5, 4, 3, 2, 4]
_COLS18_SEM = ["BACKBONE (L0–L10)", "NECK · FPN 上向き (L11–L16)", "HEAD (L17)"]
_ROLES18_SEM = {
    "4": "P3 として L15 でも使う", "6": "P4 として L12 でも使う",
    "13": "補助出力（40×40）として SemanticSegment へ", "16": "主出力（80×80）として SemanticSegment へ",
}

_COL29_RTDETR = [0]*10 + [1]*12 + [2]*6 + [3]
_ROW29_RTDETR = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9,              # L0-L9: HGNetv2 Backbone
    11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,      # L10-L21: AIFI + FPN 上向き
    1, 4, 5, 7, 9, 10,                          # L22-L27: PAN 下向き
    5,                                          # L28: RTDETRDecoder
]
_COLS29_RTDETR = ["BACKBONE · HGNetv2 (L0–L9)", "ENCODER · AIFI + FPN (L10–L21)", "NECK · PAN 下向き (L22–L27)", "DECODER (L28)"]
_ROLES29_RTDETR = {
    "3": "P3 (80×80) として L19 でも使う", "7": "P4 (40×40) として L14 でも使う",
    "12": "FPN P5 として L26 でも使う", "17": "FPN P4 として L23 でも使う",
    "21": "P3/8 (80×80) 特徴として RTDETRDecoder へ", "24": "P4/16 (40×40) 特徴として RTDETRDecoder へ", "27": "P5/32 (20×20) 特徴として RTDETRDecoder へ",
}

# 上部モデル切替ナビの表示順
MODEL_NAV_ORDER = [
    "yolov3_tiny", "yolov5",
    "yolov8", "yolov8_seg", "yolov8_pose", "yolov8_obb", "yolov8_cls", "yolov8_oiv7",
    "yolov9", "yolov9_seg", "yolov10",
    "yolo11", "yolo11_seg", "yolo11_pose", "yolo11_obb", "yolo11_cls", "yolo11_gray", "yoloe_11_seg",
    "yolo12",
    "yolo26", "yolo26_seg", "yolo26_pose", "yolo26_obb", "yolo26_cls", "yolo26_depth", "yolo26_sem", "yolo26_text", "yoloe_26_seg",
    "rtdetr_l",
]

MODELS = {
    "yolo11": dict(
        id="yolo11", nav_label="11", title="YOLO11n", task="detect", weights="yolo11n.pt", out_html="yolo11_viz.html", data_dir="data/yolo11",
        can_infer=True, attn_layer=10, col_of=_COL24, row_of=_ROW24, cols=_COLS24, roles=_ROLES24,
        names=["Conv · P1/2", "Conv · P2/4", "C3k2", "Conv · P3/8", "C3k2 · P3", "Conv · P4/16", "C3k2 · P4",
               "Conv · P5/32", "C3k2", "SPPF", "C2PSA · P5", "Upsample ×2", "Concat (+P4)", "C3k2 · N4",
               "Upsample ×2", "Concat (+P3)", "C3k2 · 出力 P3", "Conv s2", "Concat (+N4)", "C3k2 · 出力 P4",
               "Conv s2", "Concat (+P5)", "C3k2 · 出力 P5", "Detect"],
    ),
    "yolo11_seg": dict(
        id="yolo11_seg", nav_label="11-seg", title="YOLO11n-seg", task="seg", weights="yolo11n-seg.pt", out_html="yolo11_seg_viz.html", data_dir="data/yolo11_seg",
        can_infer=False, attn_layer=10, col_of=_COL24, row_of=_ROW24, cols=_COLS24, roles=_ROLES24,
        names=["Conv · P1/2", "Conv · P2/4", "C3k2", "Conv · P3/8", "C3k2 · P3", "Conv · P4/16", "C3k2 · P4",
               "Conv · P5/32", "C3k2", "SPPF", "C2PSA · P5", "Upsample ×2", "Concat (+P4)", "C3k2 · N4",
               "Upsample ×2", "Concat (+P3)", "C3k2 · 出力 P3", "Conv s2", "Concat (+N4)", "C3k2 · 出力 P4",
               "Conv s2", "Concat (+P5)", "C3k2 · 出力 P5", "Segment Head"],
    ),
    "yolo11_pose": dict(
        id="yolo11_pose", nav_label="11-pose", title="YOLO11n-pose", task="pose", weights="yolo11n-pose.pt", out_html="yolo11_pose_viz.html", data_dir="data/yolo11_pose",
        can_infer=False, attn_layer=10, col_of=_COL24, row_of=_ROW24, cols=_COLS24, roles=_ROLES24,
        names=["Conv · P1/2", "Conv · P2/4", "C3k2", "Conv · P3/8", "C3k2 · P3", "Conv · P4/16", "C3k2 · P4",
               "Conv · P5/32", "C3k2", "SPPF", "C2PSA · P5", "Upsample ×2", "Concat (+P4)", "C3k2 · N4",
               "Upsample ×2", "Concat (+P3)", "C3k2 · 出力 P3", "Conv s2", "Concat (+N4)", "C3k2 · 出力 P4",
               "Conv s2", "Concat (+P5)", "C3k2 · 出力 P5", "Pose Head"],
    ),
    "yolo12": dict(
        id="yolo12", nav_label="12", title="YOLO12n", task="detect", weights="yolo12n.pt", out_html="yolo12_viz.html", data_dir="data/yolo12",
        can_infer=False, attn_layer=8, col_of=_COL22, row_of=_ROW22, cols=_COLS22, roles=_ROLES22,
        names=["Conv · P1/2", "Conv · P2/4", "C3k2", "Conv · P3/8", "C3k2 · P3", "Conv · P4/16", "A2C2f · P4",
               "Conv · P5/32", "A2C2f · P5", "Upsample ×2", "Concat (+P4)", "A2C2f · N4",
               "Upsample ×2", "Concat (+P3)", "A2C2f · 出力 P3", "Conv s2", "Concat (+N4)", "A2C2f · 出力 P4",
               "Conv s2", "Concat (+P5)", "C3k2 · 出力 P5", "Detect"],
    ),
    "yolo26": dict(
        id="yolo26", nav_label="26", title="YOLO26n", task="detect", weights="yolo26n.pt", out_html="yolo26_viz.html", data_dir="data/yolo26",
        can_infer=False, attn_layer=10, col_of=_COL24, row_of=_ROW24, cols=_COLS24, roles=_ROLES24,
        names=["Conv · P1/2", "Conv · P2/4", "C3k2", "Conv · P3/8", "C3k2 · P3", "Conv · P4/16", "C3k2 · P4",
               "Conv · P5/32", "C3k2", "SPPF", "C2PSA · P5", "Upsample ×2", "Concat (+P4)", "C3k2 · N4",
               "Upsample ×2", "Concat (+P3)", "C3k2 · 出力 P3", "Conv s2", "Concat (+N4)", "C3k2 · 出力 P4",
               "Conv s2", "Concat (+P5)", "C3k2+PSA · P5", "Detect (DFLなし)"],
    ),
    "yolo26_seg": dict(
        id="yolo26_seg", nav_label="26-seg", title="YOLO26n-seg", task="seg", weights="yolo26n-seg.pt", out_html="yolo26_seg_viz.html", data_dir="data/yolo26_seg",
        can_infer=False, attn_layer=10, col_of=_COL24, row_of=_ROW24, cols=_COLS24, roles=_ROLES24,
        names=["Conv · P1/2", "Conv · P2/4", "C3k2", "Conv · P3/8", "C3k2 · P3", "Conv · P4/16", "C3k2 · P4",
               "Conv · P5/32", "C3k2", "SPPF", "C2PSA · P5", "Upsample ×2", "Concat (+P4)", "C3k2 · N4",
               "Upsample ×2", "Concat (+P3)", "C3k2 · 出力 P3", "Conv s2", "Concat (+N4)", "C3k2 · 出力 P4",
               "Conv s2", "Concat (+P5)", "C3k2+PSA · P5", "Segment26 Head"],
    ),
    "yolo26_pose": dict(
        id="yolo26_pose", nav_label="26-pose", title="YOLO26n-pose", task="pose", weights="yolo26n-pose.pt", out_html="yolo26_pose_viz.html", data_dir="data/yolo26_pose",
        can_infer=False, attn_layer=10, col_of=_COL24, row_of=_ROW24, cols=_COLS24, roles=_ROLES24,
        names=["Conv · P1/2", "Conv · P2/4", "C3k2", "Conv · P3/8", "C3k2 · P3", "Conv · P4/16", "C3k2 · P4",
               "Conv · P5/32", "C3k2", "SPPF", "C2PSA · P5", "Upsample ×2", "Concat (+P4)", "C3k2 · N4",
               "Upsample ×2", "Concat (+P3)", "C3k2 · 出力 P3", "Conv s2", "Concat (+N4)", "C3k2 · 出力 P4",
               "Conv s2", "Concat (+P5)", "C3k2+PSA · P5", "Pose26 Head"],
    ),
    "yolo26_depth": dict(
        id="yolo26_depth", nav_label="26-depth", nav_title="YOLO26n-depth (単眼深度推定)", title="YOLO26n-depth", task="depth", weights="yolo26n-depth.pt", out_html="yolo26_depth_viz.html", data_dir="data/yolo26_depth",
        can_infer=False, attn_layer=10, col_of=_COL24, row_of=_ROW24, cols=_COLS24, roles={
            "4": "P3 として L15 でも使う", "6": "P4 として L12 でも使う", "10": "P5 として L21 でも使う", "13": "N4 として L18 でも使う",
            "16": "80×80 特徴として Depth Head へ", "19": "40×40 特徴として Depth Head へ", "22": "20×20 特徴として Depth Head へ",
        },
        names=["Conv · P1/2", "Conv · P2/4", "C3k2", "Conv · P3/8", "C3k2 · P3", "Conv · P4/16", "C3k2 · P4",
               "Conv · P5/32", "C3k2", "SPPF", "C2PSA · P5", "Upsample ×2", "Concat (+P4)", "C3k2 · N4",
               "Upsample ×2", "Concat (+P3)", "C3k2 · 出力 P3", "Conv s2", "Concat (+N4)", "C3k2 · 出力 P4",
               "Conv s2", "Concat (+P5)", "C3k2+PSA · P5", "Depth Head"],
    ),
    "yolo26_sem": dict(
        id="yolo26_sem", nav_label="26-sem", nav_title="YOLO26n-sem (Semantic Seg)", title="YOLO26n-sem", task="sem", weights="yolo26n-sem.pt", out_html="yolo26_sem_viz.html", data_dir="data/yolo26_sem",
        can_infer=False, attn_layer=10, col_of=_COL18_SEM, row_of=_ROW18_SEM, cols=_COLS18_SEM, roles=_ROLES18_SEM,
        names=["Conv · P1/2", "Conv · P2/4", "C3k2", "Conv · P3/8", "C3k2 · P3", "Conv · P4/16", "C3k2 · P4",
               "Conv · P5/32", "C3k2", "SPPF", "C2PSA · P5", "Upsample ×2", "Concat (+P4)", "C3k2 · N4",
               "Upsample ×2", "Concat (+P3)", "C3k2 · 出力 P3", "SemanticSegment"],
    ),
    "yolov8_cls": dict(
        id="yolov8_cls", nav_label="v8-cls", nav_title="YOLOv8n-cls (ImageNet 1000)", title="YOLOv8n-cls", task="classify", imgsz=224, weights="yolov8n-cls.pt", out_html="yolov8_cls_viz.html", data_dir="data/yolov8_cls",
        can_infer=False, attn_layer=None, col_of=_COL10_CLS, row_of=_ROW10_CLS, cols=_COLS10_CLS, roles=_ROLES10_CLS,
        names=["Conv · P1/2", "Conv · P2/4", "C2f", "Conv · P3/8", "C2f · P3", "Conv · P4/16", "C2f · P4",
               "Conv · P5/32", "C2f · P5", "Classify"],
    ),
    "rtdetr_l": dict(
        id="rtdetr_l", nav_label="RT-DETR", nav_title="RT-DETR-L (Transformer)", title="RT-DETR-L", task="rtdetr", loader="rtdetr", weights="rtdetr-l.pt", out_html="rtdetr_l_viz.html", data_dir="data/rtdetr_l",
        can_infer=False, attn_layer=11, col_of=_COL29_RTDETR, row_of=_ROW29_RTDETR, cols=_COLS29_RTDETR, roles=_ROLES29_RTDETR,
        names=["HGStem · P2/4", "HGBlock", "DWConv · P3/8", "HGBlock · P3", "DWConv · P4/16", "HGBlock", "HGBlock", "HGBlock · P4",
               "DWConv · P5/32", "HGBlock · P5", "Conv 1×1", "AIFI · Self-Attn", "Conv 1×1 · FPN P5", "Upsample ×2",
               "Conv 1×1 (P4)", "Concat (+P4)", "RepC3", "Conv 1×1 · FPN P4", "Upsample ×2", "Conv 1×1 (P3)",
               "Concat (+P3)", "RepC3 · 出力 P3", "Conv s2", "Concat (+FPN P4)", "RepC3 · 出力 P4", "Conv s2",
               "Concat (+FPN P5)", "RepC3 · 出力 P5", "RTDETRDecoder"],
    ),
    "yolov8": dict(
        id="yolov8", nav_label="v8", title="YOLOv8n", task="detect", weights="yolov8n.pt", out_html="yolov8_viz.html", data_dir="data/yolov8",
        can_infer=False, attn_layer=None, col_of=_COL23, row_of=_ROW23, cols=_COLS23, roles=_ROLES23,
        names=["Conv · P1/2", "Conv · P2/4", "C2f", "Conv · P3/8", "C2f · P3", "Conv · P4/16", "C2f · P4",
               "Conv · P5/32", "C2f", "SPPF · P5", "Upsample ×2", "Concat (+P4)", "C2f · N4",
               "Upsample ×2", "Concat (+P3)", "C2f · 出力 P3", "Conv s2", "Concat (+N4)", "C2f · 出力 P4",
               "Conv s2", "Concat (+P5)", "C2f · 出力 P5", "Detect"],
    ),
    "yolov8_seg": dict(
        id="yolov8_seg", nav_label="v8-seg", title="YOLOv8n-seg", task="seg", weights="yolov8n-seg.pt", out_html="yolov8_seg_viz.html", data_dir="data/yolov8_seg",
        can_infer=False, attn_layer=None, col_of=_COL23, row_of=_ROW23, cols=_COLS23, roles=_ROLES23,
        names=["Conv · P1/2", "Conv · P2/4", "C2f", "Conv · P3/8", "C2f · P3", "Conv · P4/16", "C2f · P4",
               "Conv · P5/32", "C2f", "SPPF · P5", "Upsample ×2", "Concat (+P4)", "C2f · N4",
               "Upsample ×2", "Concat (+P3)", "C2f · 出力 P3", "Conv s2", "Concat (+N4)", "C2f · 出力 P4",
               "Conv s2", "Concat (+P5)", "C2f · 出力 P5", "Segment Head"],
    ),
    "yolov8_pose": dict(
        id="yolov8_pose", nav_label="v8-pose", title="YOLOv8n-pose", task="pose", weights="yolov8n-pose.pt", out_html="yolov8_pose_viz.html", data_dir="data/yolov8_pose",
        can_infer=False, attn_layer=None, col_of=_COL23, row_of=_ROW23, cols=_COLS23, roles=_ROLES23,
        names=["Conv · P1/2", "Conv · P2/4", "C2f", "Conv · P3/8", "C2f · P3", "Conv · P4/16", "C2f · P4",
               "Conv · P5/32", "C2f", "SPPF · P5", "Upsample ×2", "Concat (+P4)", "C2f · N4",
               "Upsample ×2", "Concat (+P3)", "C2f · 出力 P3", "Conv s2", "Concat (+N4)", "C2f · 出力 P4",
               "Conv s2", "Concat (+P5)", "C2f · 出力 P5", "Pose Head"],
    ),
    "yolov9": dict(
        id="yolov9", nav_label="v9", title="YOLOv9t", task="detect", weights="yolov9t.pt", out_html="yolov9_viz.html", data_dir="data/yolov9",
        can_infer=False, attn_layer=None, col_of=_COL23, row_of=_ROW23, cols=_COLS23, roles=_ROLES23,
        names=["Conv · P1/2", "Conv · P2/4", "ELAN1", "AConv · P3/8", "RepNCSPELAN4 · P3", "AConv · P4/16",
               "RepNCSPELAN4 · P4", "AConv · P5/32", "RepNCSPELAN4", "SPPELAN · P5", "Upsample ×2", "Concat (+P4)",
               "RepNCSPELAN4 · N4", "Upsample ×2", "Concat (+P3)", "RepNCSPELAN4 · P3", "AConv s2", "Concat (+N4)",
               "RepNCSPELAN4 · P4", "AConv s2", "Concat (+P5)", "RepNCSPELAN4 · P5", "Detect"],
    ),
    "yolov10": dict(
        id="yolov10", nav_label="v10", title="YOLOv10n", task="detect", weights="yolov10n.pt", out_html="yolov10_viz.html", data_dir="data/yolov10",
        can_infer=False, attn_layer=10, col_of=_COL24, row_of=_ROW24, cols=_COLS24, roles=_ROLES24,
        names=["Conv · P1/2", "Conv · P2/4", "C2f", "Conv · P3/8", "C2f · P3", "SCDown · P4/16", "C2f · P4",
               "SCDown · P5/32", "C2f", "SPPF", "PSA · P5", "Upsample ×2", "Concat (+P4)", "C2f · N4",
               "Upsample ×2", "Concat (+P3)", "C2f · 出力 P3", "Conv s2", "Concat (+N4)", "C2f · 出力 P4",
               "SCDown s2", "Concat (+P5)", "C2fCIB · 出力 P5", "v10Detect"],
    ),
    "yolov3_tiny": dict(
        id="yolov3_tiny", nav_label="v3-tiny", nav_title="YOLOv3-tinyu (2-Scale Darknet)", title="YOLOv3-tinyu", task="detect", weights="yolov3-tinyu.pt", out_html="yolov3_tiny_viz.html", data_dir="data/yolov3_tiny",
        can_infer=False, attn_layer=None, col_of=_COL21_V3T, row_of=_ROW21_V3T, cols=_COLS21_V3T, roles=_ROLES21_V3T,
        names=["Conv · 3→16", "MaxPool s2", "Conv · 16→32", "MaxPool s2", "Conv · 32→64", "MaxPool s2",
               "Conv · 64→128", "MaxPool s2", "Conv · 128→256 P4", "MaxPool s2", "Conv · 256→512", "ZeroPad",
               "MaxPool s1", "Conv · 512→1024", "Conv 1×1 · P5", "Conv · 出力 P5", "Conv 1×1 · FPN",
               "Upsample ×2", "Concat (+P4)", "Conv · 出力 P4", "Detect (2-Scale)"],
    ),
    "yolov5": dict(
        id="yolov5", nav_label="v5", nav_title="YOLOv5nu (C3 Backbone)", title="YOLOv5nu", task="detect", weights="yolov5nu.pt", out_html="yolov5_viz.html", data_dir="data/yolov5",
        can_infer=False, attn_layer=None, col_of=_COL25_V5, row_of=_ROW25_V5, cols=_COLS25_V5, roles=_ROLES25_V5,
        names=["Conv · P1/2", "Conv · P2/4", "C3", "Conv · P3/8", "C3 · P3", "Conv · P4/16", "C3 · P4",
               "Conv · P5/32", "C3", "SPPF · P5", "Conv 1×1", "Upsample ×2", "Concat (+P4)", "C3",
               "Conv 1×1 · N4", "Upsample ×2", "Concat (+P3)", "C3 · 出力 P3", "Conv s2", "Concat (+N4)",
               "C3 · 出力 P4", "Conv s2", "Concat (+P5)", "C3 · 出力 P5", "Detect"],
    ),
    "yolov8_obb": dict(
        id="yolov8_obb", nav_label="v8-obb", nav_title="YOLOv8n-obb (回転矩形 DOTA 15)", title="YOLOv8n-obb", task="obb", weights="yolov8n-obb.pt", out_html="yolov8_obb_viz.html", data_dir="data/yolov8_obb",
        can_infer=False, attn_layer=None, col_of=_COL23, row_of=_ROW23, cols=_COLS23, roles=_ROLES23,
        names=["Conv · P1/2", "Conv · P2/4", "C2f", "Conv · P3/8", "C2f · P3", "Conv · P4/16", "C2f · P4",
               "Conv · P5/32", "C2f", "SPPF · P5", "Upsample ×2", "Concat (+P4)", "C2f · N4",
               "Upsample ×2", "Concat (+P3)", "C2f · 出力 P3", "Conv s2", "Concat (+N4)", "C2f · 出力 P4",
               "Conv s2", "Concat (+P5)", "C2f · 出力 P5", "OBB Head"],
    ),
    "yolov8_oiv7": dict(
        id="yolov8_oiv7", nav_label="v8-oiv7", nav_title="YOLOv8n-oiv7 (Open Images 601ch)", title="YOLOv8n-oiv7", task="detect", weights="yolov8n-oiv7.pt", out_html="yolov8_oiv7_viz.html", data_dir="data/yolov8_oiv7",
        can_infer=False, attn_layer=None, max_cam_classes=20, col_of=_COL23, row_of=_ROW23, cols=_COLS23, roles=_ROLES23,
        names=["Conv · P1/2", "Conv · P2/4", "C2f", "Conv · P3/8", "C2f · P3", "Conv · P4/16", "C2f · P4",
               "Conv · P5/32", "C2f", "SPPF · P5", "Upsample ×2", "Concat (+P4)", "C2f · N4",
               "Upsample ×2", "Concat (+P3)", "C2f · 出力 P3", "Conv s2", "Concat (+N4)", "C2f · 出力 P4",
               "Conv s2", "Concat (+P5)", "C2f · 出力 P5", "Detect (601ch)"],
    ),
    "yolov9_seg": dict(
        id="yolov9_seg", nav_label="v9-seg", nav_title="YOLOv9c-seg (ADown + RepNCSPELAN4)", title="YOLOv9c-seg", task="seg", weights="yolov9c-seg.pt", out_html="yolov9_seg_viz.html", data_dir="data/yolov9_seg",
        can_infer=False, attn_layer=None, col_of=_COL23, row_of=_ROW23, cols=_COLS23, roles=_ROLES23,
        names=["Conv · P1/2", "Conv · P2/4", "RepNCSPELAN4", "ADown · P3/8", "RepNCSPELAN4 · P3", "ADown · P4/16",
               "RepNCSPELAN4 · P4", "ADown · P5/32", "RepNCSPELAN4", "SPPELAN · P5", "Upsample ×2", "Concat (+P4)",
               "RepNCSPELAN4 · N4", "Upsample ×2", "Concat (+P3)", "RepNCSPELAN4 · P3", "ADown s2", "Concat (+N4)",
               "RepNCSPELAN4 · P4", "ADown s2", "Concat (+P5)", "RepNCSPELAN4 · P5", "Segment Head"],
    ),
    "yolo11_obb": dict(
        id="yolo11_obb", nav_label="11-obb", nav_title="YOLO11n-obb (回転矩形 DOTA 15)", title="YOLO11n-obb", task="obb", weights="yolo11n-obb.pt", out_html="yolo11_obb_viz.html", data_dir="data/yolo11_obb",
        can_infer=False, attn_layer=10, col_of=_COL24, row_of=_ROW24, cols=_COLS24, roles=_ROLES24,
        names=["Conv · P1/2", "Conv · P2/4", "C3k2", "Conv · P3/8", "C3k2 · P3", "Conv · P4/16", "C3k2 · P4",
               "Conv · P5/32", "C3k2", "SPPF", "C2PSA · P5", "Upsample ×2", "Concat (+P4)", "C3k2 · N4",
               "Upsample ×2", "Concat (+P3)", "C3k2 · 出力 P3", "Conv s2", "Concat (+N4)", "C3k2 · 出力 P4",
               "Conv s2", "Concat (+P5)", "C3k2 · 出力 P5", "OBB Head"],
    ),
    "yolo11_cls": dict(
        id="yolo11_cls", nav_label="11-cls", nav_title="YOLO11n-cls (ImageNet 1000 + C2PSA)", title="YOLO11n-cls", task="classify", imgsz=224, weights="yolo11n-cls.pt", out_html="yolo11_cls_viz.html", data_dir="data/yolo11_cls",
        can_infer=False, attn_layer=9, col_of=_COL11_CLS, row_of=_ROW11_CLS, cols=_COLS11_CLS, roles=_ROLES11_CLS,
        names=["Conv · P1/2", "Conv · P2/4", "C3k2", "Conv · P3/8", "C3k2 · P3", "Conv · P4/16", "C3k2 · P4",
               "Conv · P5/32", "C3k2", "C2PSA · P5", "Classify"],
    ),
    "yolo11_gray": dict(
        id="yolo11_gray", nav_label="11-gray", nav_title="YOLO11n-grayscale (1ch 入力)", title="YOLO11n-grayscale", task="detect", in_ch=1, weights="yolo11n-grayscale.pt", out_html="yolo11_gray_viz.html", data_dir="data/yolo11_gray",
        can_infer=False, attn_layer=10, col_of=_COL24, row_of=_ROW24, cols=_COLS24, roles=_ROLES24,
        names=["Conv · 1→16", "Conv · P2/4", "C3k2", "Conv · P3/8", "C3k2 · P3", "Conv · P4/16", "C3k2 · P4",
               "Conv · P5/32", "C3k2", "SPPF", "C2PSA · P5", "Upsample ×2", "Concat (+P4)", "C3k2 · N4",
               "Upsample ×2", "Concat (+P3)", "C3k2 · 出力 P3", "Conv s2", "Concat (+N4)", "C3k2 · 出力 P4",
               "Conv s2", "Concat (+P5)", "C3k2 · 出力 P5", "Detect"],
    ),
    "yoloe_11_seg": dict(
        id="yoloe_11_seg", nav_label="E11-seg", nav_title="YOLOE-11s-seg-pf (Prompt-Free 4585ch)", title="YOLOE-11s-seg-pf", task="yoloe_seg", weights="yoloe-11s-seg-pf.pt", out_html="yoloe_11_seg_viz.html", data_dir="data/yoloe_11_seg",
        can_infer=False, attn_layer=10, max_cam_classes=15, col_of=_COL24, row_of=_ROW24, cols=_COLS24, roles=_ROLES24,
        names=["Conv · P1/2", "Conv · P2/4", "C3k2", "Conv · P3/8", "C3k2 · P3", "Conv · P4/16", "C3k2 · P4",
               "Conv · P5/32", "C3k2", "SPPF", "C2PSA · P5", "Upsample ×2", "Concat (+P4)", "C3k2 · N4",
               "Upsample ×2", "Concat (+P3)", "C3k2 · 出力 P3", "Conv s2", "Concat (+N4)", "C3k2 · 出力 P4",
               "Conv s2", "Concat (+P5)", "C3k2 · 出力 P5", "YOLOESegment"],
    ),
    "yolo26_obb": dict(
        id="yolo26_obb", nav_label="26-obb", nav_title="YOLO26n-obb (回転矩形 DFLなし)", title="YOLO26n-obb", task="obb", weights="yolo26n-obb.pt", out_html="yolo26_obb_viz.html", data_dir="data/yolo26_obb",
        can_infer=False, attn_layer=10, col_of=_COL24, row_of=_ROW24, cols=_COLS24, roles=_ROLES24,
        names=["Conv · P1/2", "Conv · P2/4", "C3k2", "Conv · P3/8", "C3k2 · P3", "Conv · P4/16", "C3k2 · P4",
               "Conv · P5/32", "C3k2", "SPPF", "C2PSA · P5", "Upsample ×2", "Concat (+P4)", "C3k2 · N4",
               "Upsample ×2", "Concat (+P3)", "C3k2 · 出力 P3", "Conv s2", "Concat (+N4)", "C3k2 · 出力 P4",
               "Conv s2", "Concat (+P5)", "C3k2+PSA · P5", "OBB26 Head"],
    ),
    "yolo26_cls": dict(
        id="yolo26_cls", nav_label="26-cls", nav_title="YOLO26n-cls (ImageNet 1000 + C2PSA)", title="YOLO26n-cls", task="classify", imgsz=224, weights="yolo26n-cls.pt", out_html="yolo26_cls_viz.html", data_dir="data/yolo26_cls",
        can_infer=False, attn_layer=9, col_of=_COL11_CLS, row_of=_ROW11_CLS, cols=_COLS11_CLS, roles=_ROLES11_CLS,
        names=["Conv · P1/2", "Conv · P2/4", "C3k2", "Conv · P3/8", "C3k2 · P3", "Conv · P4/16", "C3k2 · P4",
               "Conv · P5/32", "C3k2", "C2PSA · P5", "Classify"],
    ),
    "yolo26_text": dict(
        id="yolo26_text", nav_label="26-text", nav_title="YOLO26n-text (テキスト回転検出)", title="YOLO26n-text", task="obb", weights="yolo26n-text.pt", out_html="yolo26_text_viz.html", data_dir="data/yolo26_text",
        can_infer=False, attn_layer=10, col_of=_COL24, row_of=_ROW24, cols=_COLS24, roles=_ROLES24,
        names=["Conv · P1/2", "Conv · P2/4", "C3k2", "Conv · P3/8", "C3k2 · P3", "Conv · P4/16", "C3k2 · P4",
               "Conv · P5/32", "C3k2", "SPPF", "C2PSA · P5", "Upsample ×2", "Concat (+P4)", "C3k2 · N4",
               "Upsample ×2", "Concat (+P3)", "C3k2 · 出力 P3", "Conv s2", "Concat (+N4)", "C3k2 · 出力 P4",
               "Conv s2", "Concat (+P5)", "C3k2+PSA · P5", "OBB26 (Text)"],
    ),
    "yoloe_26_seg": dict(
        id="yoloe_26_seg", nav_label="E26-seg", nav_title="YOLOE-26n-seg-pf (Prompt-Free 4585ch)", title="YOLOE-26n-seg-pf", task="yoloe_seg", weights="yoloe-26n-seg-pf.pt", out_html="yoloe_26_seg_viz.html", data_dir="data/yoloe_26_seg",
        can_infer=False, attn_layer=10, max_cam_classes=15, col_of=_COL24, row_of=_ROW24, cols=_COLS24, roles=_ROLES24,
        names=["Conv · P1/2", "Conv · P2/4", "C3k2", "Conv · P3/8", "C3k2 · P3", "Conv · P4/16", "C3k2 · P4",
               "Conv · P5/32", "C3k2", "SPPF", "C2PSA · P5", "Upsample ×2", "Concat (+P4)", "C3k2 · N4",
               "Upsample ×2", "Concat (+P3)", "C3k2 · 出力 P3", "Conv s2", "Concat (+N4)", "C3k2 · 出力 P4",
               "Conv s2", "Concat (+P5)", "C3k2+PSA · P5", "YOLOESegment26"],
    ),
}
