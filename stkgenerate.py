import win32com.client
import random
import math
import sys
from datetime import datetime, timedelta
import pywintypes
from win32com.client import constants

# 1. 连接 STK 应用并获取当前场景
try:
    stk_app = win32com.client.Dispatch("STK11.Application")
except Exception as e:
    print("无法连接到 STK 11，请确认 STK 是否已正确安装。", e)
    sys.exit(1)

stk_app.Visible = True
stk_app.UserControl = True
stk_root = stk_app.Personality2
scenario = stk_root.CurrentScenario
if scenario is None:
    print("当前没有打开的场景，请在 STK 中打开或创建一个场景。")
    sys.exit(1)

# 2. 设置仿真时间：10分钟（例如：2025年1月1日 00:00:00 至 00:10:00）
start_time = "1 Jan 2025 00:00:00.000"
end_time = "1 Jan 2025 00:10:00.000"
scenario.SetTimePeriod(start_time, end_time)
stk_root.Rewind()

# 3. 定义区域和仿真参数
# 区域中心（大地坐标）：东经 118°，北纬 26°
center_lon = 118.6
center_lat = 32.5
# 此区域4km×4km，转换为平面坐标时，我们设区域边界为 x, y ∈ [-2, 2] km

# 车辆仿真时间：10分钟，总计 10 个时间步（每步1分钟）
total_minutes = 100
steps = total_minutes   # 每分钟一个步长
dt = 1 / 600.0         # 每步的时长，单位为小时

# 4. 每个 Aircraft 的模拟：随机生成起点、随机速度（[0,50] km/h）和初始方向（单位：弧度）
num_vehicles = 40

# 固定转换系数：纬度1° ≈ 111 km，
# 经度1° ≈ 111*cos(center_lat) km，center_lat采用弧度进行计算
cos_center = math.cos(math.radians(center_lat))

for i in range(num_vehicles):
    # 随机生成起点：原始代码中利用区域内随机偏移
    # 注意：max_lat_offset 和 max_lon_offset（单位：度）用于生成起始经纬度
    lat_deg_per_km = 1 / 111.0
    lon_deg_per_km = 1 / (111.0 * cos_center)
    max_lat_offset_deg = 2 * lat_deg_per_km
    max_lon_offset_deg = 2 * lon_deg_per_km

    delta_lat = random.uniform(-max_lat_offset_deg, max_lat_offset_deg)
    delta_lon = random.uniform(-max_lon_offset_deg, max_lon_offset_deg)
    startLat = center_lat + delta_lat
    startLon = center_lon + delta_lon

    # 将起点转换为平面坐标 (x, y) 单位 km，相对于中心点
    x = (startLon - center_lon) * (111 * cos_center)
    y = (startLat - center_lat) * 111

    # 随机生成速度（km/h）和初始方向（0～360°，转为弧度）
    speed_kmh = random.uniform(0, 50)
    heading_deg = random.uniform(0, 360)
    theta = math.radians(heading_deg)  # 当前运动方向
    v = speed_kmh  # km/h

    # 记录每个时间步的位置：每步 (x, y, 时间分钟)
    sim_positions = []
    sim_positions.append((x, y, 0))
    # 迭代模拟每分钟的运动，并判断碰撞边界反弹
    for step in range(steps):
        # 计算位移（km）：dt为小时，所以位移 = v * dt
        dx = v * math.cos(theta) * dt
        dy = v * math.sin(theta) * dt
        new_x = x + dx
        new_y = y + dy

        # 如果超出区域【边界 x∈[-2,2] 或 y∈[-2,2]】，反射处理：
        # 对于水平边界，反转垂直速度；对于垂直边界，反转水平速度。
        if new_x > 2:
            overshoot = new_x - 2
            new_x = 2 - overshoot
            # 反转水平分量：相当于 vx 取负
            vx = v * math.cos(theta)
            vy = v * math.sin(theta)
            vx = -vx
            theta = math.atan2(vy, vx)
        elif new_x < -2:
            overshoot = -2 - new_x
            new_x = -2 + overshoot
            vx = v * math.cos(theta)
            vy = v * math.sin(theta)
            vx = -vx
            theta = math.atan2(vy, vx)
        if new_y > 2:
            overshoot = new_y - 2
            new_y = 2 - overshoot
            vx = v * math.cos(theta)
            vy = v * math.sin(theta)
            vy = -vy
            theta = math.atan2(vy, vx)
        elif new_y < -2:
            overshoot = -2 - new_y
            new_y = -2 + overshoot
            vx = v * math.cos(theta)
            vy = v * math.sin(theta)
            vy = -vy
            theta = math.atan2(vy, vx)

        # 更新当前点
        x, y = new_x, new_y
        sim_positions.append((x, y, step + 1))

    # 将模拟结果（平面坐标）转换回大地坐标：
    # 纬度： center_lat + (y/111)
    # 经度：  center_lon + (x / (111*cos(center_lat)))
    waypoints = []
    for (x_val, y_val, t_min) in sim_positions:
        lat = center_lat + (y_val / 111)
        lon = center_lon + (x_val / (111 * cos_center))
        waypoints.append((lat, lon, t_min))

    # 创建 Aircraft 对象
    veh_name = f"Vehicle_{i + 1}"
    try:
        aircraft = scenario.Children.New(1, veh_name)
    except pywintypes.com_error as e:
        if 'already exists' in str(e):
            print(f"警告：{veh_name} 已存在，跳过创建。")
            continue
        else:
            raise

    # 设置航路类型、速度确定方法及高度参照
    aircraft.SetRouteType(9)  # ePropagatorGreatArc
    route = aircraft.Route
    route.Method = 0  # eDetermineTimeAccFromVel
    route.SetAltitudeRefType(0)  # eWayPtAltRefMSL

    # 速度转换：km/h -> km/sec
    speed_km_sec = speed_kmh / 3600.0

    # 清除已有航路点（若有）
    try:
        route.Waypoints.RemoveAll()
    except Exception:
        pass

    # 基础起始时间
    base_time = datetime.strptime("1 Jan 2025 00:00:00.000", "%d %b %Y %H:%M:%S.%f")

    # 添加航路点
    for (lat, lon, t_min) in waypoints:
        current_time_str = (base_time + timedelta(minutes=t_min)) \
                               .strftime("%d %b %Y %H:%M:%S.%f")[:-3]
        wp = route.Waypoints.Add()
        wp.Latitude = lat
        wp.Longitude = lon
        wp.Altitude = 0  # 地面高度，单位 km
        wp.Speed = speed_km_sec

    # 插值平滑轨迹
    route.Propagate()

    print(
        f"{veh_name}: 初始速度 {speed_kmh:.2f} km/h, 初始方向 {math.degrees(theta):.2f}°, 航路点数量 {len(waypoints)}")

num_stations = 4
max_lat_offset_deg = 2 * (1/111.0)                       # 纬度偏移范围，对应 ±2 km
max_lon_offset_deg = 2 * (1/(111.0 * cos_center))        # 经度偏移范围，对应 ±2 km

for j in range(num_stations):
    # 随机生成基站名称和位置
    station_name = f"BaseStation_{j+1}"
    delta_lat = random.uniform(-max_lat_offset_deg, max_lat_offset_deg)
    delta_lon = random.uniform(-max_lon_offset_deg, max_lon_offset_deg)
    lat = center_lat + delta_lat
    lon = center_lon + delta_lon

    # 创建 Facility（eFacility = 8）:contentReference[oaicite:0]{index=0}
    try:
        fac = scenario.Children.New(8, station_name)
    except pywintypes.com_error as e:
        if 'already exists' in str(e):
            print(f"警告：{station_name} 已存在，跳过。")
            fac = scenario.Children.Item(station_name)
        else:
            raise

    # 设置地理位置
    fac.Position.AssignGeodetic(lat, lon, 0.0)

    # 在 Facility 下创建 Sensor（eSensor = 20）:contentReference[oaicite:1]{index=1}
    try:
        sensor = fac.Children.New(20, f"{station_name}_Sensor")
        # 设置 Sensor 为简单圆锥模式，并指定圆锥半角为 180°（即全方位球面覆盖）:contentReference[oaicite:2]{index=2}
        sensor.SetPatternType(constants.eSnSimpleConic)
        simpleConic = sensor.Pattern  # 自动转型为 IAgSnSimpleConicPattern
        simpleConic.ConeAngle = 180  # 半角 180°，在地面向上即形成地平面 1 km 圆形覆盖

        # 设置传感器指向（固定指向垂直向上，以地面法线为基准）
        sensor.SetPointingType(constants.eSnPtFixed)
        fixedPt = sensor.Pointing  # 自动转型为 IAgSnPtFixed
        azEl = fixedPt.Orientation.ConvertTo(constants.eAzEl)
        azEl.Azimuth = 0
        azEl.Elevation = 90  # 垂直向上
        fixedPt.Orientation.Assign(azEl)
    except pywintypes.com_error as e:
        if 'already exists' in str(e):
            print(f"警告：{station_name} 已存在，跳过。")
            fac = scenario.Children.Item(station_name)
        else:
            raise



    print(f"{station_name}: 位置 ({lat:.6f}, {lon:.6f})，已添加半径 1 km Sensor 覆盖")
