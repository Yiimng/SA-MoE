import pandas as pd
from staticmap3 import StaticMap, CircleMarker  # staticmap3 也兼容这个 import

CSV_PATH = "/home/wangyiming/MModel/NewMoE/data/METR-LA/sensor_locations_la.csv"
OUT_PATH = "metr_la_sensors.png"

# 读取坐标表：通常列为 index, sensor_id, latitude, longitude
df = pd.read_csv(CSV_PATH)
df.columns = [c.strip().lower() for c in df.columns]

# 兼容不同列名/多余列（常见：index/sensor_id/latitude/longitude）
if "longitude" not in df.columns or "latitude" not in df.columns:
    raise ValueError(f"CSV columns not found. Got columns={list(df.columns)}")

lons = df["longitude"].astype(float).tolist()
lats = df["latitude"].astype(float).tolist()

# 创建静态地图画布（会根据所有 marker 的范围自动选取合适的中心与缩放）
# url_template 指定瓦片服务（OpenStreetMap）
m = StaticMap(
    1600,
    1600,
    80,
    url_template="https://a.tile.openstreetmap.org/{z}/{x}/{y}.png",
)

# 画点（207 个点会比较密：点半径建议小一些）
for lon, lat in zip(lons, lats):
    # 先画一层白色描边（更显眼），再画红点
    m.add_marker(CircleMarker((lon, lat), "white", 10))
    m.add_marker(CircleMarker((lon, lat), "#ff2d2d", 6))

img = m.render()  # 自动 fit bounds
img.save(OUT_PATH)

print(f"Saved: {OUT_PATH}")
print(
    "BBox:",
    f"lat[{min(lats):.5f}, {max(lats):.5f}]",
    f"lon[{min(lons):.5f}, {max(lons):.5f}]",
)
