import math

# WGS-84 椭球参数
a  = 6378137.0               # 赤道半径（m）
f  = 1 / 298.257223563       # 扁率
e2 = 2*f - f*f               # 偏心率平方

def geodetic_to_ecef(lat_deg, lon_deg, h=0.0):
    """
    将大地坐标 (纬度, 经度, 高程) → ECEF (X, Y, Z)
    :param lat_deg: 纬度（度）
    :param lon_deg: 经度（度）
    :param h:       高程（m），默认为 0
    :return: (X, Y, Z) in meters
    """
    # 1) 转弧度
    phi   = math.radians(lat_deg)
    lam   = math.radians(lon_deg)
    # 2) 卯酉圈曲率半径
    N = a / math.sqrt(1 - e2 * math.sin(phi)**2)
    # 3) 计算 X, Y, Z
    X = (N + h) * math.cos(phi) * math.cos(lam)
    Y = (N + h) * math.cos(phi) * math.sin(lam)
    Z = (N*(1 - e2) + h) * math.sin(phi)
    return X, Y, Z

# 例：118.6°E, 32.5°N, h=0
x, y, z = geodetic_to_ecef(32.5, 118.6, 0.0)
print(f"ECEF: X={x:.1f} m, Y={y:.1f} m, Z={z:.1f} m")
