from stereo_eval import compare_cpu_cuda, run_demo

POSITION = {"x": -1.25, "y": 1.50, "z": -0.50}
ROTATION = {"x": 0.0, "y": 70.0}

# 1. Porównanie 1:1 CPU kontra CUDA na tej samej klatce
compare_cpu_cuda(
    scene="FloorPlan1",
    position=POSITION,
    rotation=ROTATION,
    baseline_m=0.10,
    D=64,
    P1=5,
    P2=30,
    max_depth=8.0,
    show_2d_preview=True,
)

# 2. Podgląd 3D -- demo osobno na CPU i CUDA
# run_demo(device="cpu", scene="FloorPlan1", position=POSITION, rotation=ROTATION)
# run_demo(device="cuda", scene="FloorPlan1", position=POSITION, rotation=ROTATION)
