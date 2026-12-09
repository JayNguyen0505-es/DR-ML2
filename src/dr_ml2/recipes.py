"""Completed FULLB recipes; DINOv2 exists only for the locked ITUNE member."""

MODELS = {
    "b7": dict(
        timm="tf_efficientnet_b7_ns",
        sizes=[512],
        epochs=[15],
        lr=[2e-5],
        head_lr=[2e-4],
        wd=1e-4,
        pre="clahe",
        head="reg",
    ),
    "dinov2": dict(
        timm="vit_base_patch14_dinov2.lvd142m",
        sizes=[518],
        epochs=[20],
        lr=[1e-4],
        head_lr=[1e-3],
        wd=0.05,
        pre="rgb",
        head="reg",
    ),
}
