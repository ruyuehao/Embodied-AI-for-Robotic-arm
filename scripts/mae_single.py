import sys
sys.path.insert(0, "/persistent/mine")
import numpy as np, torch
from src.envs.bimanual_genesis_env import BimanualGenesisEnv
from scenes.bimanual_scene import BimanualSceneConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors
import pyarrow.parquet as pq

use_usd = sys.argv[1] == "usd"
if not use_usd:
    import scenes.bimanual_scene as bs
    for task in bs.TASK_OBJECTS:
        for obj in bs.TASK_OBJECTS[task]:
            obj["_usd_bak"] = obj.pop("usd", None)

policy = SmolVLAPolicy.from_pretrained("checkpoints/smolvla_bimanual_v2/final").to("cuda").eval()
cfg = policy.config
preprocess, postprocess = make_pre_post_processors(
    cfg, "checkpoints/smolvla_bimanual_v2/final",
    preprocessor_overrides={"device_processor": {"device": "cuda"}},
)
df = pq.read_table("datasets/handover_book/data/chunk-000/file-000.parquet").to_pandas()
gt = [np.asarray(df["action"].iloc[i]).reshape(-1)[:14] for i in range(150)]

left = np.array([-0.225, 0.329, -0.307, -0.065, 0.047, 0.049, 0.035, -0.035])
right = np.array([0.175, 0.329, -0.307, -0.065, 0.047, 0.049, 0.035, -0.035])
cfg_scene = BimanualSceneConfig(seed=42, task="handover_book", left_home=left, right_home=right)
env = BimanualGenesisEnv(cfg_scene)
env.initialize()
obs = env.reset()
errs = []
for i in range(150):
    batch = preprocess(obs)
    with torch.inference_mode():
        pred = policy.select_action(batch)
    act = np.asarray(postprocess(pred)).reshape(-1)[:14]
    errs.append(np.abs(act - gt[i]))
    obs, _, _, _ = env.step(act)
errs = np.array(errs)
tag = "USD" if use_usd else "mesh"
print(f"[{tag}] closed-loop 150-step MAE: {errs.mean():.4f} rad = {np.rad2deg(errs.mean()):.1f}°")
print(f"[{tag}] left arm 6-joint: {errs[:,:6].mean():.4f} rad  right arm 6-joint: {errs[:,7:13].mean():.4f} rad")
