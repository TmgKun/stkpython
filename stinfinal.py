import copy
import numpy as np
import math
import random
import matplotlib.pyplot as plt

# 若使用强化学习网络，则需要 pytorch
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from datetime import datetime, timedelta

#########################
# 仿真环境参数设置
#########################
AREA_SIZE = 4000          # m，场景大小4km*4km
NUM_USERS = 40
NUM_BS    = 4
BS_COVERAGE = 1000        # m

# Starlink 卫星参数
STARLINK_ALTITUDE       = 550e3       # 550 km
STARLINK_COVERAGE_RADIUS= 350e3       # 350 km
STARLINK_MIN_ELEVATION  = 30          # deg
STARLINK_BANDWIDTH      = 1e7        # Hz
STARLINK_TX_POWER       = 10          # W

# 基站位置 (后续转换到 ECEF)
BS_positions = np.random.uniform(0, AREA_SIZE, size=(NUM_BS, 2))

# 强化学习动作空间
ACTION_DECISION_DIM = 2    # 0=保持，1=切换
ACTION_DIM = 2

# 时间参数
EPOCH_LENGTH = 600         # 秒/epoch
NUM_EPOCHS   = 100

# 物理常数 & 链路预算参数
C                   = 3e8              # 光速 m/s
CARRIER_FREQUENCY   = 12e9             # 12 GHz
LAMBDA              = C / CARRIER_FREQUENCY
K_B                 = 1.38e-23         # 玻尔兹曼常数 J/K
SYSTEM_TEMPERATURE  = 500              # 系统噪声温度 K
BANDWIDTH           = STARLINK_BANDWIDTH  # Hz
NOISE_POWER         = K_B * SYSTEM_TEMPERATURE * BANDWIDTH  # W

packet_size         = 5e6             # bits

TRAFFIC_WEIGHTS = {
    "conversation": (0.0909, 0.8182, 0.0909),
    "interactive" : (0.1429, 0.1429, 0.7143),
    "streaming"   : (0.7352, 0.2067, 0.0582),
    "background"  : (0.1513, 0.0519, 0.7968)
}

# WGS-84 椭球体参数
_A  = 6378137.0
_F  = 1/298.257223563
_E2 = 2*_F - _F*_F

# 场景中心地理坐标（UE 初始位置对应经纬高）
UE_LAT, UE_LON, UE_H = 32.5, 118.6, 0.0

# 用户速度范围（m/s）
SPEED_MIN, SPEED_MAX = 10.0, 27.78

# 流量模型：每时隙平均包数与包大小
LAMBDA_PKTS    = 8                     # 包/时隙
PKT_SIZE_BYTES = 0.1 * 1024**2         # 0.1 MB = 0.1×2^20 bytes

# 地面基站可用带宽
B_bs = 2e7                           # Hz

# 切换阈值与自适应边界
MIN_HOM, MAX_HOM         = 0.001, 0.2
MIN_TTT, MAX_TTT         = 1, 10
LATE_THRESHOLD, EARLY_THRESHOLD = 50, 50

# 切换惩罚成本
k_cost = 0.15

#########################
# 坐标转换工具
#########################
def geodetic_to_ecef(lat_deg, lon_deg, h=0.0):
    """将地理坐标 (lat, lon, height) 转到 ECEF (X, Y, Z)。"""
    phi = math.radians(lat_deg)
    lam = math.radians(lon_deg)
    N   = _A / math.sqrt(1 - _E2 * math.sin(phi)**2)
    X   = (N + h) * math.cos(phi) * math.cos(lam)
    Y   = (N + h) * math.cos(phi) * math.sin(lam)
    Z   = (N*(1 - _E2) + h) * math.sin(phi)
    return np.array([X, Y, Z])

def enu_to_ecef(x_e, y_n, z_u, lat0, lon0, h0=0.0):
    """
    将局部东-北-天坐标 (x_e, y_n, z_u) 转到以 (lat0, lon0, h0) 为原点的 ECEF。
    """
    # 原点 ECEF
    X0, Y0, Z0 = geodetic_to_ecef(lat0, lon0, h0)
    # 本地基向量（行：东、北、天）
    phi = math.radians(lat0)
    lam = math.radians(lon0)
    t = np.array([
        [-math.sin(lam),               math.cos(lam),               0],
        [-math.sin(phi)*math.cos(lam), -math.sin(phi)*math.sin(lam), math.cos(phi)],
        [ math.cos(phi)*math.cos(lam),  math.cos(phi)*math.sin(lam), math.sin(phi)]
    ])
    vec_enu  = np.array([x_e, y_n, z_u])
    vec_ecef = t.T.dot(vec_enu) + np.array([X0, Y0, Z0])
    return vec_ecef

#########################
# 归一化 & 衰落模型
#########################
R_STATIC_MAX   = 100e6  # 100 Mbps
T_STATIC_MAX   = 0.1     # s
BER_STATIC_MAX = 1e-1

def norm_R(R):
    return np.clip(R / R_STATIC_MAX, 0.0, 1.0)

def norm_t(t):
    return np.clip((T_STATIC_MAX - t) / T_STATIC_MAX, 0.0, 1.0)

def norm_BER(BER):
    return np.clip((BER_STATIC_MAX - BER) / BER_STATIC_MAX, 0.0, 1.0)

def rician_fading_gain(K: float) -> float:
    """
    Rician fading power gain sampling
    K: Rician K-factor
    returns: linear power gain
    """
    # LOS amplitude and scatter std dev (Omega normalized to 1)
    z = math.sqrt(K / (K + 1))
    sigma = math.sqrt(1 / (2 * (K + 1)))
    # Real part with LOS
    x = np.random.normal(loc=z, scale=sigma)
    # Imaginary part scatter only
    y = np.random.normal(loc=0.0, scale=sigma)
    # Envelope
    h = math.sqrt(x**2 + y**2)
    return h**2

#########################
# 用户类
#########################
class User:
    def __init__(self, uid: int):
        """
        用户对象，包含本地平面位置 + ECEF 坐标，
        以及用于切换决策的各种状态变量。
        """
        self.uid = uid

        # ——— 接收天线增益 ——— #
        G_re_bs_db  = 0    # 基站 (dBi) 定义 UE 端接收天线增益 G=1
        G_re_sat_db = 18   # 卫星 (dBi) 定义 UE 端接收天线增益
        self.G_re_bs  = 10 ** (G_re_bs_db  / 10) # G=1
        self.G_re_sat = 10 ** (G_re_sat_db / 10) # G=63.1(Ka频段典型值)

        # ——— 本地 ENU 平面坐标 初始化 ——— #
        # 如果场景中 UE 一定在中心移动，可固定 pos=[0,0]
        self.pos = np.array([
            random.uniform(0, AREA_SIZE),
            random.uniform(0, AREA_SIZE)
        ], dtype=float)

        # ——— 对应 ECEF 坐标 ——— #
        self.ecef = enu_to_ecef(
            x_e=self.pos[0],
            y_n=self.pos[1],
            z_u=0.0,
            lat0=UE_LAT,
            lon0=UE_LON,
            h0=UE_H
        )

        # ——— 运动参数 ——— #
        self.direction = random.uniform(0, 2 * math.pi)  # 运动方向（弧度）
        self.speed     = random.uniform(SPEED_MIN, SPEED_MAX)

        # ——— 切换辅助状态 ——— #
        self.conn           = 0       # 0=卫星, 1=基站
        self._ho_watch      = {'t0': None, 'old_E': None}
        self.HOM            = 0.03    # A3/A4/D1事件效用函数差值offset
        self.TTT            = 5       # 初始定义时隙数
        self.late_count     = 0       # 定义本用户在本循环下的过晚切换次数
        self.early_count    = 0       # 定义本用户在本循环下的过早切换次数
        self.want_handover  = 0       # 定义满足切换条件的小区
        self.ttt_counter    = 0       # 定义本用户每个小区满足关系式的时隙数

        # ——— 历史统计 ——— #
        self.traffic_type     = random.choice(list(TRAFFIC_WEIGHTS.keys())) #定义流量类型
        self.hist_sat_channel = 0.5 #历史卫星信道质量
        self.hist_bs_channel  = 0.5 #历史BS信道质量
        self.hist_utility     = 0.0 #“效用”或“服务质量”指标的移动平均
        self.last_reward      = 0.0 #上一个时隙此用户得到的即时奖励值
        self.current_sat_id   = None #上一次与该用户建立连接的卫星标识

        # ——— 流量统计 ——— #
        self.new_traffic_bits = 0 #本时隙（或本步）新产生的业务数据量
        self.a3_offset        = 0.1 #“吞吐量 A3 事件”判定的阈值偏置（U）
        self.a3_counter       = 0 #

        self.buffer_bits   = 0.0 #排队数据数
        self.last_throughput = 0.0 #上一个时隙中实际传输出去的吞吐量
        self.last_queue_delay = 0.0 #上一个时隙在排队层面产生的时延估计

    def generate_traffic(self) -> None:
        """根据泊松分布生成本时隙到达的新流量 (bit)。"""
        n_pkts = np.random.poisson(LAMBDA_PKTS)
        self.new_traffic_bits = n_pkts * PKT_SIZE_BYTES
        # 累加到排队队列
        self.buffer_bits += self.new_traffic_bits

    def update_position(self, dt: float = 1.0) -> None:
        """
        更新本地平面位置并同步 ECEF：
          1) 直线运动 + 边界反射
          2) 重新计算 ECEF
        """
        # 1) 平面内移动
        dx, dy = self.speed * math.cos(self.direction) * dt, \
                 self.speed * math.sin(self.direction) * dt
        self.pos += np.array([dx, dy])

        # 边界反射
        for idx in (0, 1):
            if self.pos[idx] < 0:
                self.pos[idx] = -self.pos[idx]
                self.direction = math.pi - self.direction
            elif self.pos[idx] > AREA_SIZE:
                self.pos[idx] = 2 * AREA_SIZE - self.pos[idx]
                self.direction = math.pi - self.direction

        # 2) 同步更新 ECEF
        self.ecef = enu_to_ecef(
            x_e=self.pos[0],
            y_n=self.pos[1],
            z_u=0.0,
            lat0=UE_LAT,
            lon0=UE_LON,
            h0=UE_H
        )

class Satellite:
    def __init__(self,
                 sat_id: int,
                 scenario_epoch: datetime,
                 times: np.ndarray,       # 星历时间偏移数组 [s]
                 positions: np.ndarray,   # ECEF 坐标 Nx3
                 bandwidth: float = STARLINK_BANDWIDTH, #链路带宽
                 tx_power: float = STARLINK_TX_POWER, #卫星发射功率
                 min_elevation: float = STARLINK_MIN_ELEVATION):
        self.sat_id         = sat_id
        self.scenario_epoch = scenario_epoch
        self.times          = times            # np.array of floats (s)
        self.ephem_pos      = positions        # shape (N,3)
        self.bandwidth      = bandwidth
        self.tx_power       = tx_power
        self.min_elevation  = min_elevation
        # 初始位置设为星历第一个点
        self.position       = positions[0].copy()
        # 卫星天线增益（线性）
        G_tr_sat_db = 30  # dBi
        self.G_tr     = 10 ** (G_tr_sat_db / 10)

    def update_position_from_ephemeris(self, current_time: datetime):
        """
        根据当前 UTC 时间，在本星历（scenario_epoch + times）中插值更新 self.position。
        如果超出范围，则取首尾。
        """
        t_sec = (current_time - self.scenario_epoch).total_seconds()
        idx = np.searchsorted(self.times, t_sec)
        if idx <= 0:
            self.position = self.ephem_pos[0]
        elif idx >= len(self.times):
            self.position = self.ephem_pos[-1]
        else:
            t0, t1 = self.times[idx-1], self.times[idx]
            p0, p1 = self.ephem_pos[idx-1], self.ephem_pos[idx]
            alpha  = (t_sec - t0) / (t1 - t0)
            self.position = (1 - alpha) * p0 + alpha * p1

    def compute_performance(self, user) -> tuple[float, float, float] or None:
        """
        基于用户 ECEF 坐标和卫星 ECEF 坐标计算链路性能 (R, t, BER)：
          1) 可视性 & 仰角判断
          2) 自由空间路径损耗链路预算
          3) 吞吐 R (bit/s)、时延 t (s)、误码率 BER
        """
        # —— 1) 斜距 & 水平距离 & 仰角 —— #
        vec = self.position - user.ecef
        d   = np.linalg.norm(vec)
        if d < 1e-6:
            return None
        # 水平距（仅取 XY 平面分量）
        horiz = np.linalg.norm(vec[:2])
        elev = math.degrees(math.atan2(STARLINK_ALTITUDE, horiz))
        if elev < self.min_elevation:
            return None
        # Rician gain
        K_sat = 0
        fading_gain = rician_fading_gain(K_sat)
        # —— 2) 自由空间路径损耗 + 天线增益 + 系统噪声 —— #
        G_rx = user.G_re_sat
        snr  = (self.tx_power * self.G_tr * G_rx * LAMBDA**2 * fading_gain) \
               / ((4 * math.pi * d)**2 * NOISE_POWER)

        # —— 3) 物理层性能指标 —— #
        R      = self.bandwidth * math.log2(1 + snr)   # 理论吞吐 bit/s
        t_tx   = packet_size / R                       # 传输时延
        t_prop = d / C                                 # 传播时延
        # —— 4) 排队时延 —— #
        arrival_rate = user.new_traffic_bits  # λ (bit/s) :contentReference[oaicite:0]{index=0}
        service_rate = R  # μ (bit/s)

        if service_rate > arrival_rate:
            rho = arrival_rate / service_rate  # 系统利用率 ρ=λ/μ :contentReference[oaicite:1]{index=1}
            # 平均排队时延 W_q = ρ/(μ - λ) (s) :contentReference[oaicite:2]{index=2}
            t_queue = rho / (service_rate - arrival_rate)
        else:
            # 若 λ ≥ μ，系统不稳定，直接认为排队时延趋于无穷
            t_queue = float('inf')
        BER    = 0.5 * math.erfc(math.sqrt(snr))       # BER

        return R, (t_tx + t_prop+t_queue), BER


def load_stk_ephemeris(file_path: str):
    """
    读取 STK 导出的 .e 文件，返回：
      - scenario_epoch: datetime 对象
      - times:   np.ndarray of time offsets (s) 升序
      - pos:     np.ndarray shape (N,3) 的 ECEF 位置 (m)
    """
    times = []
    pos   = []
    scenario_epoch = None
    reading = False

    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            # 1) 匹配 ScenarioEpoch
            if "ScenarioEpoch" in line:
                # 例如: ScenarioEpoch    1 Jan 2025 00:00:00.000000
                _, val = line.split(None, 1)
                scenario_epoch = datetime.strptime(val, "%d %b %Y %H:%M:%S.%f")
                continue

            # 2) 找到 EphemerisTimePosVel 标记后开始读数据
            if line.startswith("EphemerisTimePosVel"):
                reading = True
                continue

            if reading:
                # 遇到 END 则结束
                if line.startswith("END"):
                    break
                # 跳过空行或注释
                if not line or line.startswith('#'):
                    continue

                parts = line.split()
                # 至少要有 时间 偏移, X, Y, Z
                if len(parts) < 4:
                    continue

                # 解析
                t_off = float(parts[0])
                x, y, z = map(float, parts[1:4])
                times.append(t_off)
                pos.append([x, y, z])

    if scenario_epoch is None:
        raise ValueError(f"No ScenarioEpoch found in {file_path}")

    # 转成 numpy 数组，并按时间升序
    times = np.array(times, dtype=float)
    pos   = np.array(pos,   dtype=float)

    # 如果时序不是升序，强制排序
    sort_idx = np.argsort(times)
    times = times[sort_idx]
    pos   = pos[sort_idx]

    return scenario_epoch, times, pos


#########################
# 基站类：统一 ECEF 坐标 & 完整链路预算
#########################
class BaseStation:
    def __init__(self,
                 bs_id: int,
                 local_xy: tuple,
                 bandwidth: float = B_bs,
                 tx_power: float = 1e2):
        self.bs_id     = bs_id
        self.bandwidth = bandwidth
        self.tx_power  = tx_power
        self.local_xy  = np.array(local_xy, dtype=float)
        G_tr_bs_db     = 15
        self.G_tr      = 10 ** (G_tr_bs_db / 10)
        self.ecef      = enu_to_ecef(
            self.local_xy[0], self.local_xy[1], 0.0,
            UE_LAT, UE_LON, UE_H
        )
        # 新增：当前连接数，默认 0
        self.current_load = 0

    def compute_performance(self, user):
        """
        使用本地平面距离 + 自由空间链路预算 计算 (R, t, BER):
          1) 计算平面距离 d_local，若超出 BS_COVERAGE 则不可用
          2) Rician 衰落模型
          3) SNR = Pt·Gtr·Grx·λ²·fading / ((4πd_local)²·NOISE_POWER)
          4) R = B·log2(1 + SNR)
             t = packet_size/R + d_local/C
             BER = 0.5·erfc(√SNR)
        """
        # 1) 平面距离 & 覆盖判断
        d_local = np.linalg.norm(self.local_xy - user.pos)
        if d_local > BS_COVERAGE:
            return None

        # 2) Rician 衰落增益 & SNR
        K_bs = 5
        fading_gain = rician_fading_gain(K_bs)
        G_rx = user.G_re_bs
        snr = (self.tx_power * self.G_tr * G_rx * LAMBDA ** 2 * fading_gain) \
              / ((4 * math.pi * d_local) ** 2 * NOISE_POWER)

        # 3) 带宽分摊：所有连接到此 BS 的用户共享带宽
        eff_bw = self.bandwidth / max(1, self.current_load)

        # 4) 物理层指标
        R = eff_bw * math.log2(1 + snr)  # bit/s
        t = packet_size / R + d_local / C  # s
        BER = 0.5 * math.erfc(math.sqrt(snr))  # 误码率

        return R, t, BER


#########################
# 环境类：卫星星历驱动、ECEF 坐标統一
#########################


class STINEnv:
    def __init__(self):
        # —— 场景中心地理参考 —— #
        self.origin_lat = 32.5      # °N
        self.origin_lon = 118.6     # °E
        self.origin_h   = 0.0       # m
        # 场景中心 ECEF (场景中心ecef坐标）
        self.origin_ecef = geodetic_to_ecef(
            self.origin_lat,
            self.origin_lon,
            self.origin_h
        )

        # —— 用户列表 & 时间步 —— #
        self.users    = [User(uid) for uid in range(NUM_USERS)] #40个用户实例
        self.timestep = 0

        # —— 基站列表 —— #
        self.base_stations = []
        BS_xy = np.random.uniform(0, AREA_SIZE, size=(NUM_BS, 2))
        for i, (x_e, y_n) in enumerate(BS_xy):
            bs = BaseStation(
                bs_id=i,
                local_xy=(x_e, y_n),
                bandwidth=B_bs,
                tx_power=1e3
            )
            self.base_stations.append(bs)

        # —— 星历文件加载 —— #
        sat_files = [
            'Satellite1.e','Satellite2.e','Satellite3.e',
            'Satellite4.e','Satellite5.e','Satellite6.e'
        ]
        self.sat_epochs = []
        self.sat_times  = []
        self.sat_pos    = []
        for f in sat_files:
            ep, ts, ps = load_stk_ephemeris(f)
            self.sat_epochs.append(ep)
            self.sat_times .append(ts)
            self.sat_pos   .append(ps)

        # —— 卫星实例化（使用星历） —— #
        self.satellites = []
        for i, (ep, ts, ps) in enumerate(zip(self.sat_epochs, self.sat_times, self.sat_pos)):
            sat = Satellite(
                sat_id         = i,
                scenario_epoch = ep,
                times          = ts,
                positions      = ps,
                bandwidth      = STARLINK_BANDWIDTH,
                tx_power       = STARLINK_TX_POWER,
                min_elevation  = STARLINK_MIN_ELEVATION
            )
            self.satellites.append(sat)

        # —— 切换参数 & 统计 —— #
        self.alpha, self.beta       = 0.01, 1 #hom和ttt自适应更新时的更新值
        self.MIN_HOM, self.MAX_HOM  = MIN_HOM, MAX_HOM #边界
        self.MIN_TTT, self.MAX_TTT  = MIN_TTT, MAX_TTT #边界
        self.ho_failures            = {'early':0,'late':0}
        self._handover_watch        = {} #记录当前正在观测的正在符合条件中的可用小区

    def reset(self):
        """每个epoch开始重置所有 UE 状态并返回初始 state"""
        self.users = [User(uid) for uid in range(NUM_USERS)]
        for u in self.users:
            u.conn            = random.choice([0,1])
            u.current_sat_id  = 0 if u.conn == 0 else None
            u.ttt_counter     = 0
            u.want_handover   = 0
        self.timestep = 0
        self.ho_failures = {'early':0,'late':0}
        self._handover_watch.clear()
        return self.get_states()

    def _compute_current_E(self, user, current_time):
        """计算用户当前所连链路的多属性效用 E_current。"""
        # —— 先更新所连卫星的位置 —— #
        if user.conn == 0 and user.current_sat_id is not None:
            sat = self.satellites[user.current_sat_id]
            sat.update_position_from_ephemeris(current_time)

        # 1) 原始性能
        if user.conn == 1:
            # 基站 记录连接基站的环境参数 并计算R,t,ber
            dists = [np.linalg.norm(bs.ecef - user.ecef) for bs in self.base_stations]
            bs    = self.base_stations[int(np.argmin(dists))]
            perf  = bs.compute_performance(user)
        else:
            # 卫星 记录连接卫星的环境参数 并计算R,t,ber
            sat = next((s for s in self.satellites if s.sat_id == user.current_sat_id), None)
            perf = sat.compute_performance(user) if sat else None

        if perf is None:
            return 0.0
        R, t, BER = perf

        # 2) 归一化
        nR = norm_R(R)
        nT = norm_t(t)
        nB = norm_BER(BER)

        # 3) 多属性合成
        w1, w2, w3 = TRAFFIC_WEIGHTS[user.traffic_type]
        return w1*nR + w2*nT + w3*nB

    def _compute_E_from_performance(self, R, t, BER, traffic_type):
        """
        将物理层性能 (R, t, BER) → 多属性效用 E。
        R    : 吞吐 (bit/s)
        t    : 时延 (s)
        BER  : 误码率
        traffic_type: 用户业务类型，用于加权
        """
        # 1) 静态归一化
        nR = norm_R(R)       # [0,1]
        nT = norm_t(t)       # [0,1]
        nB = norm_BER(BER)   # [0,1]

        # 2) 按业务权重合成
        w1, w2, w3 = TRAFFIC_WEIGHTS[traffic_type]
        return w1 * nR + w2 * nT + w3 * nB

    def _get_candidate_utilities(self, user, current_time):
        """
        返回 [(link_type, id, utility), …]：
        - link_type ∈ {'bs','sat'}
        - id 为 bs_id 或 sat_id
        - utility 为用 _compute_current_E 计算的多属性效用
        """
        cands = []

        # —— 基站候选 —— # 记录所有可用基站的效用用于后续连接决策
        for bs in self.base_stations:
            # 基站不动，无需更新位置
            perf = bs.compute_performance(user)
            if perf is None:
                continue
            R, t, BER = perf
            E = self._compute_E_from_performance(R, t, BER, user.traffic_type)
            cands.append(('bs', bs.bs_id, E))

        # —— 卫星候选 —— # 记录所有可用卫星的效用用于后续连接决策
        for sat in self.satellites:
            # 实时插值当前卫星位置
            sat.update_position_from_ephemeris(current_time)
            perf = sat.compute_performance(user)
            if perf is None:
                continue
            R, t, BER = perf
            E = self._compute_E_from_performance(R, t, BER, user.traffic_type)
            cands.append(('sat', sat.sat_id, E))

        return cands

    def get_states(self):
        """
        在 each timestep 里被调用，先更新所有卫星到当前时刻，
        再对每个 UE 计算状态向量。
        此步骤是第一步 获取切换测量状态变量 用于hppo和sac算法决策
        """
        current_time = self.sat_epochs[0] + timedelta(seconds=self.timestep)

        # 1) 更新所有卫星位置
        for sat in self.satellites:
            sat.update_position_from_ephemeris(current_time)

        # 2) 更新所有 UE 的 ECEF（因为 pos 在 ENU 平面上滚动）
        for u in self.users:
            x_e, y_n = u.pos
            u.ecef   = enu_to_ecef(x_e, y_n, 0.0,
                                   self.origin_lat, self.origin_lon, self.origin_h)

        states = []
        for user in self.users:
            # —— 最近基站信息 —— #
            d_bs_list = [np.linalg.norm(bs.ecef - user.ecef) for bs in self.base_stations]
            bs_idx    = int(np.argmin(d_bs_list))
            bs        = self.base_stations[bs_idx]
            d_bs      = d_bs_list[bs_idx]
            perf_bs   = bs.compute_performance(user)
            chan_bs   = (perf_bs[0] / bs.bandwidth) if perf_bs else 0.0

            # —— 卫星可见 & 信道 —— #
            visible = []
            for sat in self.satellites:
                # sat.position 已更新为 ECEF
                perf = sat.compute_performance(user)
                if perf is not None:
                    visible.append((sat, perf))
            if visible:
                # 取吞吐最大的那个卫星
                sat, (R_sat, t_sat, BER_sat) = max(visible, key=lambda x: x[1][0])

                # 计算本地 ENU 投影以得水平距离 & 仰角
                vec_ecef = sat.position - user.ecef
                # 构造 ENU→ECEF 旋转矩阵 T，再反转：ECEF→ENU = T^T
                phi = math.radians(self.origin_lat)
                lam = math.radians(self.origin_lon)
                T = np.array([
                    [-math.sin(lam),               -math.sin(phi)*math.cos(lam),  math.cos(phi)*math.cos(lam)],
                    [ math.cos(lam),               -math.sin(phi)*math.sin(lam),  math.cos(phi)*math.sin(lam)],
                    [ 0,                             math.cos(phi),                math.sin(phi)              ]
                ])
                vec_enu  = T.dot(vec_ecef)
                horiz    = np.linalg.norm(vec_enu[:2])
                elev     = math.degrees(math.atan2(vec_enu[2], horiz))
                chan_sat = R_sat / sat.bandwidth

                # 剩余可驻留时间
                rem_time_sat = max(0.0,
                    (STARLINK_COVERAGE_RADIUS - horiz) /
                    (user.speed * (vec_enu[:2].dot([math.cos(user.direction), math.sin(user.direction)]) /
                                   (horiz+1e-9)))
                ) if horiz>0 else 0.0
            else:
                chan_sat = elev = rem_time_sat = 0.0

            # —— 构造状态向量 —— #
            hist_u    = user.hist_utility
            cur_conn  = user.conn
            speed_norm= user.speed / SPEED_MAX
            cur_R_norm= chan_bs if cur_conn==1 else chan_sat

            state = np.array([
                rem_time_sat, chan_sat, user.hist_sat_channel, elev,
                (BS_COVERAGE - d_bs)/BS_COVERAGE,  # rem_time_bs 可同理计算
                d_bs, chan_bs,
                hist_u, cur_conn,
                speed_norm, cur_R_norm
            ], dtype=np.float32)

            states.append(state)

        self.last_states = np.stack(states, axis=0)
        return self.last_states
    def get_candidates(self):
        """返回每个 UE 的所有可用小区/卫星候选列表 这里会记录所有覆盖ue的小区 但其是否可被切换由switched和是否满足handover条件决定"""
        cand_list = []
        for u in self.users:
            cands = []
            # 基站候选
            for bs in self.base_stations:
                if bs.compute_performance(u) is not None:
                    cands.append(('bs', bs.bs_id))
            # 卫星候选
            for sat in self.satellites:
                if sat.compute_performance(u) is not None:
                    cands.append(('sat', sat.sat_id))
            # 保底：至少保留当前连接
            if not cands:
                if u.conn == 1:
                    cands.append(('bs', self.base_stations[0].bs_id))
                else:
                    cands.append(('sat', self.satellites[0].sat_id))
            cand_list.append(cands)
        return cand_list

    def step(self, actions):
        """
        一次时隙推进：
        ① 用户生成流量 & 本地平面移动 → 同步 ECEF
        ② 卫星星历插值更新位置
        ③ 计算当前链路效用 & 候选列表
        ④ 3GPP A3 差分 + TTT 计数
        ⑤ RL 意图 + TTT → 执行切换
        ⑥ 误判检测 & 自适应 HOM/TTT
        ⑦ 计算奖励、更新历史，推进时钟
        """
        # 统计各 BS 当前连接数
        bs_load = {bs.bs_id: 0 for bs in self.base_stations}
        for u in self.users:
            if u.conn == 1:
                # 找到 UE 当前连接的最近基站
                nearest_bs = min(
                    self.base_stations,
                    key=lambda b: np.linalg.norm(b.local_xy - u.pos)
                )
                bs_load[nearest_bs.bs_id] += 1
        # 写回 BaseStation 对象 用于后续带宽分配
        for bs in self.base_stations:
            bs.current_load = bs_load[bs.bs_id]

        # ① 用户生产流量 & 移动
        for u in self.users:
            u.generate_traffic()
            u.update_position(dt=1.0)

        # ② 卫星位置更新
        current_time = self.sat_epochs[0] + timedelta(seconds=self.timestep)
        for sat in self.satellites:
            sat.update_position_from_ephemeris(current_time)

        # ③ 所有用户生成当前效用 & 候选链路(为switched=1做准备)
        E_current = [self._compute_current_E(u,current_time) for u in self.users]
        candidates = self.get_candidates()

        # ④ A3 差分判决：更新 a3_counter (给非强化学习算法用的)
        for idx, u in enumerate(self.users):
            # 当前服务速率
            if u.conn == 1:
                # 用平面距离选最近基站
                bs = min(self.base_stations,
                         key=lambda b: np.linalg.norm(b.local_xy - u.pos))
                perf = bs.compute_performance(u)
            else:
                sat = next(s for s in self.satellites if s.sat_id == u.current_sat_id)
                perf = sat.compute_performance(u)
            R_serv = perf[0] if perf else 0.0

            # 邻区最大速率
            R_nei = 0.0
            for link, lid in candidates[idx]:
                p = (self.base_stations[lid] if link == 'bs'
                     else next(s for s in self.satellites if s.sat_id == lid)
                     ).compute_performance(u)
                if p: R_nei = max(R_nei, p[0])

            # 差分 & TTT
            if R_nei > R_serv + u.a3_offset:
                u.a3_counter += 1
            else:
                u.a3_counter = 0

        # ⑤ 执行切换
        switched = [False] * NUM_USERS
        oldE, altE, dt_ho = [None] * NUM_USERS, [None] * NUM_USERS, [0] * NUM_USERS
        n_sw = 0
        for idx, u in enumerate(self.users):
            if actions[idx] == 1 or u.a3_counter >= u.TTT: #强化学习算法用actions判断 非强化学习算法用counter判断
                oldE[idx] = E_current[idx]
                dt_ho[idx] = u.a3_counter
                # 选最佳候选
                utils = self._get_candidate_utilities(u, current_time)
                link, lid, bestE = max(utils, key=lambda x: x[2])
                altE[idx] = bestE
                # 切换
                u.conn = 1 if link == 'bs' else 0
                u.current_sat_id = None if link == 'bs' else lid
                switched[idx] = True
                n_sw += 1
                u.a3_counter = 0

        # ⑥ 误判 & 自适应
        n_fail = 0
        for idx, u in enumerate(self.users):
            if not switched[idx]: continue
            for t in range(u.TTT): #过早切换判决
                if 0 < dt_ho[idx] < u.TTT or altE[idx] < oldE[idx]: #
                    u.early_count += 1
                    self.ho_failures['early'] += 1
                    u.HOM = min(self.MAX_HOM, u.HOM + self.alpha)
                    u.TTT = min(self.MAX_TTT, u.TTT + self.beta)
                    n_fail += 1
            if dt_ho[idx] >= u.TTT and oldE[idx] < u.HOM:
                u.late_count += 1
                self.ho_failures['late'] += 1
                u.HOM = max(self.MIN_HOM, u.HOM - self.alpha)
                u.TTT = max(self.MIN_TTT, u.TTT - self.beta)
                n_fail += 1

        # ⑦ 奖励计算 & 状态更新
        rewards = []
        for idx, u in enumerate(self.users):
            # 基站断连：平面距离超出覆盖
            lost_bs = (u.conn == 1 and
                       np.linalg.norm(
                           min(self.base_stations,
                               key=lambda b: np.linalg.norm(b.local_xy - u.pos)
                               ).local_xy - u.pos
                       ) > BS_COVERAGE)
            lost_sat = (u.conn == 0 and u.current_sat_id is None)
            if lost_bs or lost_sat:
                rewards.append(-0.3)
            else:
                E_new = self._compute_current_E(u, current_time)
                if switched[idx]:
                    cost = 0.03 + ({0: 0.1, 1: 0.03}[u.conn])
                    rewards.append(E_new - cost)
                else:
                    rewards.append(E_new)
            u.last_reward = rewards[-1]

        # 更新历史 & 时钟
        for idx, u in enumerate(self.users):
            u.hist_sat_channel = self.last_states[idx][1]
            u.hist_bs_channel = self.last_states[idx][5]
            u.hist_utility = rewards[idx]

        self.timestep += 1
        next_states = self.get_states()
        return next_states, rewards, n_sw, n_fail

#########################
# HPPO
#########################
class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=64):
        super().__init__()
        # 共享层
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
        )
        # 策略网络：输出 2 维 logits
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim), #直接产生两个 logits，分别对应“动作 0”和“动作 1”。
        )
        # 值网络
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        φ = self.shared(x)
        logits = self.actor(φ)          # 形状 [N, action_dim]
        value  = self.critic(φ).squeeze(-1)  # 形状 [N]
        return logits, value


class HPPOAgent:
    def __init__(self,
                 state_dim,
                 action_dim=2,
                 lr=1e-5,
                 gamma=0.99,
                 lam=0.95,
                 eps_clip=0.3,
                 k_epochs=5,
                 vf_coef=0.5,
                 ent_coef=0.05,
                 param_noise_std=0.1,
                 desired_kl=0.01,
                 noise_factor=1.01):
        # —— 网络 & 优化器 —— #
        self.net = ActorCritic(state_dim, action_dim).to("cpu")
        self.clean_actor = copy.deepcopy(self.net.actor)   # “干净”网络
        self.actor_opt  = optim.Adam(self.net.actor.parameters(),  lr=lr)
        self.critic_opt = optim.Adam(self.net.critic.parameters(), lr=lr)

        # —— PPO & 噪声 超参 —— #
        self.gamma       = gamma
        self.lam         = lam
        self.eps_clip    = eps_clip
        self.k_epochs    = k_epochs
        self.vf_coef     = vf_coef
        self.ent_coef    = ent_coef
        self.param_noise_std = param_noise_std
        self.desired_kl      = desired_kl
        self.noise_factor    = noise_factor

        # —— Rollout 缓存 —— #
        self.clear_memory()

    def clear_memory(self):
        self.states    = []
        self.logits    = []
        self.actions   = []
        self.log_probs = []
        self.values    = []
        self.rewards   = []
        self.dones     = []

    def apply_param_noise(self):
        """一次性在整个 rollout 前给 Actor 注入参数空间噪声"""
        # 先将干净网络拷贝到当前 Actor
        for p_clean, p in zip(self.clean_actor.parameters(),
                              self.net.actor.parameters()):
            p.data.copy_(p_clean.data)
        # 再注入高斯噪声
        for p in self.net.actor.parameters():
            if p.requires_grad:
                p.data.add_(torch.randn_like(p) * self.param_noise_std)

    def select_actions(self, states):
        # 第一次调用时或每个 rollout 前，请先调用 apply_param_noise()
        if not torch.is_tensor(states):
            states = torch.from_numpy(states).float()
        logits, values = self.net(states)
        dist = Categorical(logits=logits) #基于这两个 logits 构造 Categorical 分布，并用 .sample() 实现二元决策。
        actions = dist.sample()  # 0/1
        log_ps = dist.log_prob(actions)

        # 缓存 rollout 数据
        self.states.append(states.detach())
        self.logits.append(logits.detach())
        self.values.append(values.detach())
        self.actions.append(actions.detach())
        self.log_probs.append(log_ps.detach())

        return actions.cpu().tolist()

    def record_reward(self, rewards, dones):
        # 结束一次时间步后记录 reward 和 done
        self.rewards.append(torch.tensor(rewards, dtype=torch.float32))
        self.dones.append(torch.tensor(dones,   dtype=torch.float32))

    def compute_gae(self, last_value):
        returns, advs = [], []
        gae = 0
        vals = self.values + [last_value]
        for i in reversed(range(len(self.rewards))):
            mask  = 1.0 - self.dones[i]
            delta = self.rewards[i] + self.gamma * vals[i+1] * mask - vals[i]
            gae   = delta + self.gamma * self.lam * mask * gae
            advs.insert(0, gae)
            returns.insert(0, gae + vals[i])
        returns = torch.cat(returns)
        advs    = torch.cat(advs)
        advs    = (advs - advs.mean()) / (advs.std() + 1e-8)
        return returns, advs

    def update_policy(self):
        # 合并 rollout batch
        states    = torch.cat(self.states)
        actions   = torch.cat(self.actions)
        old_logits= torch.cat(self.logits)
        old_dist  = Categorical(logits=old_logits)
        old_lps   = old_dist.log_prob(actions)

        # 计算 returns 与 advantages
        with torch.no_grad():
            _, last_value = self.net(self.states[-1])
        returns, advs = self.compute_gae(last_value)

        # 多轮 PPO 更新
        for _ in range(self.k_epochs):
            # —— Actor 更新 —— #
            # 前向一次，仅为策略网络计算 logits
            logits, _ = self.net(states)
            dist_new = Categorical(logits=logits)

            # 早停：根据 KL 散度跳出
            kl = torch.distributions.kl_divergence(old_dist, dist_new).mean()
            if kl.item() > self.desired_kl * 1.5:
                break

            # 裁剪clip函数剪切过多的突变
            new_lps = dist_new.log_prob(actions)
            ratio = (new_lps - old_lps).exp()
            surr1 = ratio * advs
            surr2 = torch.clamp(ratio, 1 - self.eps_clip, 1 + self.eps_clip) * advs
            policy_loss = -torch.min(surr1, surr2).mean()

            # 熵正则
            entropy = dist_new.entropy().mean()

            # 组合 Actor 损失
            actor_loss = policy_loss - self.ent_coef * entropy

            # 反向并更新 Actor
            self.actor_opt.zero_grad()
            actor_loss.backward()  # <--- 这里不用 retain_graph
            self.actor_opt.step()

            # —— Critic 更新 —— #
            # 再次前向一次，仅为价值网络计算 values
            _, values = self.net(states)
            value_loss = nn.MSELoss()(values, returns)
            critic_loss = self.vf_coef * value_loss

            # 反向并更新 Critic
            self.critic_opt.zero_grad()
            critic_loss.backward()
            self.critic_opt.step()

        # 参数噪声尺度自适应调整
        if kl.item() > self.desired_kl * 1.5:
            self.param_noise_std /= self.noise_factor
        elif kl.item() < self.desired_kl / 1.5:
            self.param_noise_std *= self.noise_factor

        # 同步“干净”网络参数
        for p_clean, p in zip(self.clean_actor.parameters(),
                              self.net.actor.parameters()):
            p_clean.data.copy_(p.data)

        # 熵系数衰减
        self.ent_coef = max(1e-4, self.ent_coef * 0.995)

        # 清空缓存
        self.clear_memory()

#########################
# SAC
#########################
class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.pos = 0

    def push(self, state, action, reward, next_state, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.pos] = (state, action, reward, next_state, done)
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = map(np.stack, zip(*batch))
        return state, action, reward, next_state, done

    def __len__(self):
        return len(self.buffer)


class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, x):
        return self.net(x)  # returns Q(s, a) for both actions


class PolicyNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, x):
        return self.net(x)  # logits for both actions


class SACAgent:
    def __init__(self,
                 state_dim,
                 action_dim=ACTION_DECISION_DIM,
                 buffer_capacity=100000,
                 batch_size=256,
                 gamma=0.99,
                 tau=0.005,
                 lr=3e-4,
                 target_entropy=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ▷ 网络
        self.q1 = QNetwork(state_dim, action_dim).to(self.device)
        self.q2 = QNetwork(state_dim, action_dim).to(self.device)
        self.q1_target = QNetwork(state_dim, action_dim).to(self.device)
        self.q2_target = QNetwork(state_dim, action_dim).to(self.device)
        self.policy = PolicyNetwork(state_dim, action_dim).to(self.device)

        # ▷ 同步权重至 target
        for tgt, src in zip(self.q1_target.parameters(), self.q1.parameters()):
            tgt.data.copy_(src.data)
        for tgt, src in zip(self.q2_target.parameters(), self.q2.parameters()):
            tgt.data.copy_(src.data)

        # ▷ 优化器
        self.q1_opt      = optim.Adam(self.q1.parameters(), lr=lr)
        self.q2_opt      = optim.Adam(self.q2.parameters(), lr=lr)
        self.policy_opt  = optim.Adam(self.policy.parameters(), lr=lr)

        # ▷ 温度 α
        self.target_entropy = -action_dim if target_entropy is None else target_entropy
        self.log_alpha      = torch.zeros(1, requires_grad=True, device=self.device)
        self.alpha_opt      = optim.Adam([self.log_alpha], lr=lr)

        # ▷ 经验回放
        self.buffer     = ReplayBuffer(buffer_capacity)
        self.batch_size = batch_size
        self.gamma      = gamma
        self.tau        = tau

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def select_actions(self, states, evaluate=False):
        """
        对每个用户 state（np.array），返回 0/1 决策列表
        """
        actions = []
        for s in states:
            tensor = torch.FloatTensor(s).unsqueeze(0).to(self.device)
            logits = self.policy(tensor)
            dist   = Categorical(logits=logits)
            if evaluate:
                a = torch.argmax(dist.probs, dim=-1)
            else:
                a = dist.sample()
            actions.append(a.item())
        return actions

    def store_transition(self, state, action, reward, next_state, done):
        self.buffer.push(state, action, reward, next_state, done)

    def soft_update(self, net, target_net):
        for param, target_param in zip(net.parameters(), target_net.parameters()):
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )

    def update(self):
        if len(self.buffer) < self.batch_size:
            return

        # 1) 采样
        state, action, reward, next_state, done = self.buffer.sample(self.batch_size)
        state      = torch.FloatTensor(state).to(self.device)
        action     = torch.LongTensor(action).to(self.device)
        reward     = torch.FloatTensor(reward).to(self.device)
        next_state = torch.FloatTensor(next_state).to(self.device)
        done       = torch.FloatTensor(done).to(self.device)

        # 2) 计算 Q 目标
        next_logits = self.policy(next_state)
        next_prob   = torch.softmax(next_logits, dim=1)
        next_logp   = torch.log(next_prob + 1e-8)

        with torch.no_grad():
            q1n = self.q1_target(next_state)
            q2n = self.q2_target(next_state)
            qn  = torch.min(q1n, q2n)
            v_next = (next_prob * (qn - self.alpha * next_logp)).sum(dim=1)
            q_target = reward + self.gamma * (1 - done) * v_next

        # 3) Critic 更新
        q1_pred = self.q1(state).gather(1, action.unsqueeze(1)).squeeze(1)
        q2_pred = self.q2(state).gather(1, action.unsqueeze(1)).squeeze(1)
        q1_loss = nn.MSELoss()(q1_pred, q_target)
        q2_loss = nn.MSELoss()(q2_pred, q_target)
        self.q1_opt.zero_grad(); q1_loss.backward(); self.q1_opt.step()
        self.q2_opt.zero_grad(); q2_loss.backward(); self.q2_opt.step()

        # 4) Actor 更新
        logits = self.policy(state)
        prob   = torch.softmax(logits, dim=1)
        logp   = torch.log(prob + 1e-8)
        with torch.no_grad():
            q1_pi = self.q1(state)
            q2_pi = self.q2(state)
            q_pi  = torch.min(q1_pi, q2_pi)
        policy_loss = (prob * (self.alpha * logp - q_pi)).sum(dim=1).mean()
        self.policy_opt.zero_grad(); policy_loss.backward(); self.policy_opt.step()

        # 5) α 更新
        dist = Categorical(logits=logits)
        a_samp = dist.sample()
        logp_s = dist.log_prob(a_samp)
        alpha_loss = - (self.log_alpha * (logp_s + self.target_entropy).detach()).mean()
        self.alpha_opt.zero_grad(); alpha_loss.backward(); self.alpha_opt.step()

        # 6) 软更新 target nets
        self.soft_update(self.q1, self.q1_target)
        self.soft_update(self.q2, self.q2_target)

#########################
# Benchmark
#########################
class MaxRSSAgent:
    """
    基于最大接收信号强度（RSSI）的切换决策。
    """
    def select_actions(self, env):
        """
        env: STINEnv 实例，具有 users, base_stations, satellites, get_candidates(), compute_performance()
        返回: 每个用户在其候选列表中的选中索引
        """
        actions = []
        candidates = env.get_candidates()
        for uid, user in enumerate(env.users):
            best_idx, best_metric = 0, -float('inf')
            cand = candidates[uid]
            for idx, (link_type, link_id) in enumerate(cand):
                # 计算信道性能
                if link_type == 'bs':
                    res = env.base_stations[link_id].compute_performance(user)
                else:
                    res = next(s for s in env.satellites if s.sat_id==link_id).compute_performance(user)
                if res is None:
                    continue
                R, t, BER = res
                # 以瞬时吞吐 R => RSS
                metric = R
                if metric > best_metric:
                    best_metric, best_idx = metric, idx
            actions.append(best_idx)
        return actions


class MinLoadAgent:
    def select_actions(self, env):
        # 统计负载
        bs_load  = {bs.bs_id: 0 for bs in env.base_stations}
        sat_load = {sat.sat_id: 0 for sat in env.satellites}
        for u in env.users:
            if u.conn == 1:
                # 用 ECEF 计算最近基站
                nearest = min(env.base_stations,
                              key=lambda b: np.linalg.norm(b.ecef - u.ecef))
                bs_load[nearest.bs_id] += 1
            else:
                sat_load[u.current_sat_id] += 1

        actions = []
        candidates = env.get_candidates()
        for uid, u in enumerate(env.users):
            best_idx, best_load = 0, float('inf')
            for idx, (link_type, link_id) in enumerate(candidates[uid]):
                if link_type == 'bs':
                    load = bs_load[link_id]
                else:
                    load = sat_load[link_id]
                if load < best_load:
                    best_load, best_idx = load, idx
            actions.append(best_idx)
        return actions


class IBPSOAgent:
    """
    改进二元 PSO（IBPSO）全局切换决策。
    每时隙根据当前环境动态运行 PSO，输出 N 个用户的“是否切换”二元决策列表。
    """

    def __init__(self,
                 swarm_size: int = 30,
                 max_iter: int = 20,
                 w: float = 0.7,
                 c1: float = 2.0,
                 c2: float = 2.0):
        self.swarm_size = swarm_size
        self.max_iter   = max_iter
        self.w, self.c1, self.c2 = w, c1, c2

    def fitness(self, env, decision):
        """
        计算给定二元决策 decision（长度 N）的整体 reward 总和：
          - switch=1 时，先计算 old_E，再选最大 alt_E，reward = alt_E - HO cost
          - switch=0 时，reward = current_E
        """
        total = 0.0
        for idx, switch in enumerate(decision):
            user = env.users[idx]
            if switch == 1:
                old = env._compute_current_E(user)
                cand_utils = env._get_candidate_utilities(user)
                _, _, best_E = max(cand_utils, key=lambda x: x[2])
                # 切换成本：0.05 + overhead
                overhead = 0.1 if user.conn == 0 else 0.03
                total += best_E - 0.05 - overhead
            else:
                total += env._compute_current_E(user)
        return total

    def select_actions(self, env):
        """
        每时隙调用，运行 swarm_size × max_iter 次 PSO 迭代，返回二元决策列表。
        """
        N = len(env.users)

        # —— 1) 初始化粒子群 —— #
        X = np.random.randint(0, 2, (self.swarm_size, N))
        V = np.zeros((self.swarm_size, N), dtype=float)

        # 个体最优
        pbest     = X.copy()
        pbest_fit = np.full(self.swarm_size, -np.inf)
        # 全局最优
        gbest     = np.zeros(N, dtype=int)
        gbest_fit = -np.inf

        # —— 2) 迭代更新 —— #
        for _ in range(self.max_iter):
            # 2.1 评估并更新最优
            for i in range(self.swarm_size):
                fit = self.fitness(env, X[i])
                if fit > pbest_fit[i]:
                    pbest_fit[i] = fit
                    pbest[i]     = X[i].copy()
                if fit > gbest_fit:
                    gbest_fit = fit
                    gbest     = X[i].copy()

            # 2.2 更新速度与位置（二元 PSO）
            for i in range(self.swarm_size):
                r1 = np.random.rand(N)
                r2 = np.random.rand(N)
                # 速度更新
                V[i] = ( self.w * V[i]
                         + self.c1 * r1 * (pbest[i] - X[i])
                         + self.c2 * r2 * (gbest - X[i]) )
                # S 型传递函数
                T = 1.0 / (1.0 + np.exp(-V[i]))
                # 采样位置（二元决策）
                X[i] = (np.random.rand(N) < T).astype(int)

        # 返回最终的全局最优二元决策
        return list(gbest)

def ecef_to_enu(x, y, z, lat0, lon0, h0=0.0):
    """
    将 ECEF (x,y,z) 转换到以 (lat0, lon0, h0) 为原点的局部 ENU (东, 北, 天)。
    """
    # 先把原点转换为 ECEF
    X0, Y0, Z0 = geodetic_to_ecef(lat0, lon0, h0)
    dx, dy, dz = x - X0, y - Y0, z - Z0

    phi = math.radians(lat0)
    lam = math.radians(lon0)
    # ENU 方向余弦矩阵
    t = np.array([
        [-math.sin(lam),              math.cos(lam),             0],
        [-math.sin(phi)*math.cos(lam), -math.sin(phi)*math.sin(lam), math.cos(phi)],
        [ math.cos(phi)*math.cos(lam),  math.cos(phi)*math.sin(lam), math.sin(phi)]
    ])
    enu = t.dot(np.array([dx, dy, dz]))
    return enu  # 返回 [e, n, u]

def plot_scenario(env, steps=600, dt=1.0):
    fig, ax = plt.subplots(figsize=(6, 6))

    # helper：把 ECEF→ENU
    def to_enu(ecef):
        e, n, u = ecef_to_enu(
            ecef[0], ecef[1], ecef[2],
            env.origin_lat, env.origin_lon, env.origin_h
        )
        return e, n

    # —— 绘制基站覆盖 & 位置 —— #
    for bs in env.base_stations:
        x_bs, y_bs = to_enu(bs.ecef)
        circle_bs = plt.Circle((x_bs, y_bs), BS_COVERAGE,
                               color='orange', fill=False, linestyle='--', linewidth=1.2)
        ax.add_patch(circle_bs)
        ax.plot(x_bs, y_bs, 's', color='darkorange',
                markersize=8, label='BS' if bs.bs_id==0 else "")

    # —— 绘制卫星覆盖 & 位置 —— #
    for sat in env.satellites:
        x_sat, y_sat = to_enu(sat.position)
        circle_sat = plt.Circle((x_sat, y_sat), STARLINK_COVERAGE_RADIUS,
                                color='skyblue', fill=False, linestyle='-.', linewidth=1.0)
        ax.add_patch(circle_sat)
        ax.plot(x_sat, y_sat, '^', color='deepskyblue',
                markersize=8, label='Satellite' if sat.sat_id==0 else "")

    # —— 绘制 UE 轨迹 & 连接线 —— #
    for user in env.users:
        # user.pos 已经是 [e, n]，直接用
        traj = [user.pos.copy()]
        dir = user.direction
        for _ in range(steps):
            p = traj[-1] + np.array([user.speed*math.cos(dir)*dt,
                                     user.speed*math.sin(dir)*dt])
            # 边界反射
            for i in (0,1):
                if p[i]<0:
                    p[i]=-p[i]; dir=math.pi-dir
                elif p[i]>AREA_SIZE:
                    p[i]=2*AREA_SIZE-p[i]; dir=math.pi-dir
            traj.append(p.copy())
        traj = np.array(traj)

        color = 'orange' if user.conn==1 else 'blue'
        ax.plot(traj[:,0], traj[:,1], color=color, alpha=0.4, linewidth=1)

        end = traj[-1]
        if user.conn==1:
            # 连到最近基站（ENU 平面距离）
            bs = min(env.base_stations,
                     key=lambda b: np.linalg.norm(
                         np.array(to_enu(b.ecef)) - end))
            tgt = np.array(to_enu(bs.ecef))
        else:
            sat = next(s for s in env.satellites if s.sat_id==user.current_sat_id)
            tgt = np.array(to_enu(sat.position))
        ax.plot([end[0], tgt[0]], [end[1], tgt[1]],
                color=color, linestyle=':', linewidth=0.8)

    ax.set_xlim(0, AREA_SIZE)
    ax.set_ylim(0, AREA_SIZE)
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc='upper right')
    ax.set_title("网络场景示意图：BS & 卫星覆盖，UE 轨迹与连接")
    plt.tight_layout()
    plt.show()

#########################
# 主仿真训练流程
#########################
def run_simulation(agent, seed, update_agent=False, agent_type="HPPO"):
    # 1) 固定随机种子
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # 2) 建环境 & 重置 & 可视化
    env = STINEnv()
    states = env.reset()        # ← 先 reset
    plot_scenario(env)          # ← 再可视化

    # 3) 初始化统计容器
    epoch_rewards = []
    epoch_switches = []
    epoch_fail_probs = []

    # 4) 迭代 Epoch
    for epoch in range(1, NUM_EPOCHS+1):
        # 动态自适应的双重门限 HOM/TTT
        for u in env.users:
            if u.late_count > LATE_THRESHOLD:
                u.HOM = max(MIN_HOM, u.HOM - env.alpha)
                u.TTT = max(MIN_TTT, u.TTT - env.beta)
            if u.early_count > EARLY_THRESHOLD:
                u.HOM = min(MAX_HOM, u.HOM + env.alpha)
                u.TTT = min(MAX_TTT, u.TTT + env.beta)

        # 打印调试信息
        avg_HOM = np.mean([u.HOM for u in env.users])
        avg_TTT = np.mean([u.TTT for u in env.users])
        print(f"[Epoch {epoch}] avg_HOM={avg_HOM:.3f}, avg_TTT={avg_TTT:.1f}")

        # 清零本轮误判统计
        env.ho_failures = {'early':0,'late':0,'wrong':0}
        if agent_type.startswith("HPPO"):
            agent.clear_memory()

        epoch_rew_list = []
        total_switches  = 0
        total_failures  = 0

        # 5) 时隙循环
        for t in range(EPOCH_LENGTH):
            # 5.1) 生成决策
            if agent_type in ("HPPO","SAC"):
                actions = agent.select_actions(states)
            else:
                actions = agent.select_actions(env)

            # 5.2) 执行动作 & 获取新状态
            next_states, rewards, n_sw, n_fail = env.step(actions)

            # 5.3) 统计
            epoch_rew_list.append(np.mean(rewards))
            total_switches += n_sw
            total_failures += n_fail

            # 5.4) 学习更新
            if agent_type == "SAC":
                for i in range(NUM_USERS):
                    agent.store_transition(states[i], actions[i], rewards[i],
                                           next_states[i], done=False)
                agent.update()
            elif agent_type == "HPPO":
                agent.record_reward(rewards, [0]*NUM_USERS)

            # 5.5) 推进
            states = next_states

        # 6) HPPO 批量更新
        if agent_type == "HPPO" and update_agent:
            agent.update_policy()

        # 7) Epoch 统计打印
        avg_u     = np.mean(epoch_rew_list)
        fail_prob = total_failures/total_switches if total_switches>0 else 0.0
        bs_pct    = np.mean([u.conn==1 for u in env.users])
        sat_pct   = 1-bs_pct
        print(f"Epoch {epoch}/{NUM_EPOCHS}  AvgUtil={avg_u:.4f}  "
              f"Switches={total_switches}  FailProb={fail_prob:.4f}  "
              f"BS%={bs_pct:.2%}  SAT%={sat_pct:.2%}")

        epoch_rewards.append(avg_u)
        epoch_switches.append(total_switches)
        epoch_fail_probs.append(fail_prob)

        # 更新全局误判计数
        env.late_count  = env.ho_failures['late']
        env.early_count = env.ho_failures['early']

    return epoch_rewards, epoch_switches, epoch_fail_probs

if __name__ == "__main__":
    # —— 1) 固定随机种子 —— #
    SEED = 2
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    # —— 2) 状态维度——上文 get_states 输出 11 维 —— #
    state_dim = 11  # 4(sat) + 3(bs) + 2(hist,conn) + 2(speed,cur_R)

    # —— 3) 初始化各代理 —— #
    # HPPO: 学习“是否切换”二元决策，切换目标按最大效用选取
    hppo_agent  = HPPOAgent(state_dim=state_dim)                                  # :contentReference[oaicite:0]{index=0}
    # SAC: Soft Actor-Critic 同样输出“是否切换”二元动作
    sac_agent   = SACAgent(state_dim=state_dim)                                   # :contentReference[oaicite:1]{index=1}
    # MaxRSS: 在候选链路中选瞬时吞吐（RSSI 近似）最大的目标
    maxrss_agent = MaxRSSAgent()                                                  # :contentReference[oaicite:2]{index=2}
    # MinLoad: 在候选链路中选当前负载最小的小区/卫星
    minload_agent= MinLoadAgent()                                                 # :contentReference[oaicite:3]{index=3}
    # IBPSO: 改进二元粒子群优化，在全局范围优化 N 用户的切换决策
    ibpso_agent = IBPSOAgent()  # env 会在 select_actions 时由 run_simulation 传入 :contentReference[oaicite:4]{index=4}

    # —— 4) 依次运行各策略的仿真 —— #
    print("Running HPPO Agent Simulation...")
    hppo_rewards, hppo_switches, hppo_failures = run_simulation(
        agent=hppo_agent, seed=SEED, update_agent=True, agent_type="HPPO"
    )

    print("\nRunning SAC Agent Simulation...")
    sac_rewards, sac_switches, sac_failures = run_simulation(
        agent=sac_agent, seed=SEED, update_agent=True, agent_type="SAC"
    )

    print("\nRunning MaxRSS Baseline Simulation...")
    rss_rewards, rss_switches, rss_failures = run_simulation(
        agent=maxrss_agent, seed=SEED, update_agent=False, agent_type="MaxRSS"
    )

    print("\nRunning MinLoad Baseline Simulation...")
    load_rewards, load_switches, load_failures = run_simulation(
        agent=minload_agent, seed=SEED, update_agent=False, agent_type="MinLoad"
    )

    print("\nRunning IBPSO Baseline Simulation...")
    ibpso_rewards, ibpso_switches, ibpso_failures = run_simulation(
        agent=ibpso_agent, seed=SEED, update_agent=False, agent_type="IBPSO"
    )

    # —— 5) 合并绘图对比 —— #
    import matplotlib.pyplot as plt
    epochs = np.arange(1, NUM_EPOCHS + 1)

    plt.figure(figsize=(12, 4))

    # —— 平均效用 —— #
    plt.subplot(1, 3, 1)
    plt.plot(epochs, hppo_rewards, label="HPPO")
    plt.plot(epochs, sac_rewards, label="SAC")
    plt.plot(epochs, rss_rewards, label="MaxRSS")
    plt.plot(epochs, load_rewards, label="MinLoad")
    plt.plot(epochs, ibpso_rewards, label="IBPSO")
    plt.xlabel("Epoch")
    plt.ylabel("Avg Utility")
    plt.title("Average Utility per Epoch")
    plt.legend()
    plt.grid(True)

    # —— 切换次数 —— #
    plt.subplot(1, 3, 2)
    plt.plot(epochs, hppo_switches, label="HPPO")
    plt.plot(epochs, sac_switches, label="SAC")
    plt.plot(epochs, rss_switches, label="MaxRSS")
    plt.plot(epochs, load_switches, label="MinLoad")
    plt.plot(epochs, ibpso_switches, label="IBPSO")
    plt.xlabel("Epoch")
    plt.ylabel("Total Switches")
    plt.title("Total Switches per Epoch")
    plt.legend()
    plt.grid(True)

    # —— 切换失败率 —— #
    plt.subplot(1, 3, 3)
    plt.plot(epochs, hppo_failures, label="HPPO")
    plt.plot(epochs, sac_failures, label="SAC")
    plt.plot(epochs, rss_failures, label="MaxRSS")
    plt.plot(epochs, load_failures, label="MinLoad")
    plt.plot(epochs, ibpso_failures, label="IBPSO")
    plt.xlabel("Epoch")
    plt.ylabel("Handover Failure Prob")
    plt.title("Handover Failure Probability")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()
