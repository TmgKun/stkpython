import copy

import numpy as np
import math, random
import matplotlib.pyplot as plt

# 若使用强化学习网络，则需要 pytorch
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

#########################
# 仿真环境参数设置
#########################
AREA_SIZE = 4000          # 单位：m，场景大小4km*4km
NUM_USERS = 40
NUM_BS = 4
BS_COVERAGE = 1000        # 单位：m

# Starlink 卫星参数
STARLINK_ALTITUDE = 550e3        # 550 km
STARLINK_COVERAGE_RADIUS = 350e3 # 350 km，即350,000 m
STARLINK_MIN_ELEVATION = 30      # 最低仰角 30°
# 卫星发射功率和带宽
STARLINK_BANDWIDTH = 20e6
STARLINK_TX_POWER   = 1e2

# 基站位置（设定在4个区域中心附近）
BS_positions = np.random.uniform(
    low=0, high=AREA_SIZE,
    size=(NUM_BS, 2)
)

# 卫星数量（最低仰角30°）
NUM_SAT = 3

# 时间参数
EPOCH_LENGTH = 600    # 每个 epoch 时隙数（秒）
NUM_EPOCHS  = 100

# 信道参数
B_sat       = STARLINK_BANDWIDTH  # 卫星可用带宽
B_bs        = 20e6                # 地基基站可用带宽
noise_power = 1e-9                # 噪声功率
packet_size = 1e6                 # 每个数据包比特数

TRAFFIC_WEIGHTS = {
    "conversation": (0.0909, 0.8182, 0.0909),
    "interactive" : (0.1429, 0.1429, 0.7143),
    "streaming"   : (0.7352, 0.2067, 0.0582),
    "background"  : (0.1513, 0.0519, 0.7968)
}

# 参数归一化范围（可根据实际公式调整）
R_min, R_max         = 0, 100e6
t_min, t_max         = 0, 10
BER_min, BER_max     = 1e-6, 1e-1

# 切换成本（用于奖励函数中惩罚切换）
k_cost = 0.1

# 用户速度范围 [0,100] km/h → [0, 27.78] m/s
SPEED_MIN = 10
SPEED_MAX = 27.78

# 过早/过晚切换阈值与自适应调整边界
LATE_THRESHOLD  = 50
EARLY_THRESHOLD = 50
MIN_HOM, MAX_HOM = 0.001, 0.2
MIN_TTT, MAX_TTT = 1, 20

# 流量模型参数
LAMBDA_PKTS     = 8                  # 每用户每时隙平均到达包数
PKT_SIZE_BYTES  = 0.1 * 1024**2      # 0.1 MB

#########################
# 强化学习动作空间：何时切换
#   0 = 保持当前连接，1 = 发起切换
#########################
ACTION_DECISION_DIM = 2



#########################
# 工具函数：静态硬编码归一化
#########################
# 归一化常数
R_STATIC_MAX   = 100e6    # 最大吞吐 100 Mbps
T_STATIC_MAX   = 10       # 最大时延 10 s
BER_STATIC_MAX = 1e-1     # 最大 BER 0.1

def norm_R(R):
    """
    静态归一化吞吐率 R，范围 [0, R_STATIC_MAX]
    """
    return np.clip(R / R_STATIC_MAX, 0.0, 1.0)

def norm_t(t):
    """
    静态归一化时延 t，越小越好，用 (T_STATIC_MAX - t)/T_STATIC_MAX
    """
    return np.clip((T_STATIC_MAX - t) / T_STATIC_MAX, 0.0, 1.0)

def norm_BER(BER):
    """
    静态归一化 BER，越小越好，用 (BER_STATIC_MAX - BER)/BER_STATIC_MAX
    """
    return np.clip((BER_STATIC_MAX - BER) / BER_STATIC_MAX, 0.0, 1.0)

def rician_fading_gain(K):
    """
    Rician 衰落模型，返回功率增益
    """
    los = np.sqrt(K / (K + 1))
    sigma = np.sqrt(1 / (2 * (K + 1)))
    x = np.random.normal(0, sigma)
    y = np.random.normal(0, sigma)
    scattered = np.sqrt(x**2 + y**2)
    gain = los + scattered
    return gain**2

#########################
# 用户类
#########################
class User:
    def __init__(self, uid):
        # 接收增益（dBi -> 线性）
        G_re_bs_db  = 0
        G_re_sat_db = 18
        self.G_re_bs  = 10 ** (G_re_bs_db  / 10)
        self.G_re_sat = 10 ** (G_re_sat_db / 10)

        self.uid = uid
        # 初始化位置信息与速度
        self.pos       = np.array([
            random.uniform(0, AREA_SIZE),
            random.uniform(0, AREA_SIZE)
        ])
        self.direction = random.uniform(0, 2 * np.pi)
        self.speed     = random.uniform(SPEED_MIN, SPEED_MAX)

        # 当前连接方式：0=卫星，1=基站
        self.conn = 0

        # 用于记录上一次切换时刻与效用（过早/过晚判决所需）
        self._ho_watch = {'t0': None, 'old_E': None}
        # 初始 Hysteresis Margin 和 Time-to-Trigger
        self.HOM = 0.03
        self.TTT = 5
        # 自适应计数器
        self.late_count  = 0
        self.early_count = 0

        # 新增：RL 切换意图标记（0=保持，1=发起切换）
        self.want_handover = 0

        # 可选：3GPP A3 辅助触发计数器
        self.ttt_counter = 0

        # 随机业务类型与历史状态
        self.traffic_type     = random.choice(list(TRAFFIC_WEIGHTS.keys()))
        self.hist_sat_channel = 0.5
        self.hist_bs_channel  = 0.5
        self.hist_utility     = 0.0
        self.last_reward      = 0.0
        self.current_sat_id   = None

        # 新流量统计
        self.new_traffic_bits = 0.0

        # —— 新增 A3 判决相关 —— #
        self.a3_offset = 0.1  # 吞吐归一化偏移（相当于 ~3 dB）:contentReference[oaicite:2]{index=2}
        self.a3_counter = 0  # 差分条件保持计数
        # HOM/TTT（初始值保留）
        self.HOM = 0.03
        self.TTT = 5  # 必须持续5个时隙才能触发:contentReference[oaicite:3]{index=3}

    def generate_traffic(self):
        """每时隙到达流量（比特）"""
        n_pkts = np.random.poisson(LAMBDA_PKTS)
        self.new_traffic_bits = n_pkts * PKT_SIZE_BYTES

    def update_position(self, dt=1.0):
        """简单直线反射边界移动模型"""
        dx = self.speed * math.cos(self.direction) * dt
        dy = self.speed * math.sin(self.direction) * dt
        self.pos += np.array([dx, dy])
        # 边界反射
        for i in (0, 1):
            if self.pos[i] < 0:
                self.pos[i]   = -self.pos[i]
                self.direction = math.pi - self.direction
            elif self.pos[i] > AREA_SIZE:
                self.pos[i]   = 2 * AREA_SIZE - self.pos[i]
                self.direction = math.pi - self.direction

#########################
# 卫星类：为每颗卫星设置个性化参数
#########################
class Satellite:
    def __init__(self, sat_id, bandwidth, transmit_power, position, velocity,
                 coverage_radius, min_elevation=STARLINK_MIN_ELEVATION):
        self.sat_id         = sat_id
        self.bandwidth      = bandwidth
        self.transmit_power = transmit_power
        self.position       = np.array(position, dtype=float)
        self.velocity       = np.array(velocity, dtype=float)
        self.coverage_radius= coverage_radius
        self.min_elevation  = min_elevation
        G_tr_sat_db         = 30  # dBi
        self.G_tr           = 10 ** (G_tr_sat_db / 10)

    def update_position(self, dt):
        self.position += self.velocity * dt

    def compute_performance(self, user):
        # 覆盖与仰角判断
        d_ground = np.linalg.norm(user.pos - self.position)
        if d_ground > self.coverage_radius:
            return None
        elev = math.degrees(math.atan2(STARLINK_ALTITUDE, d_ground))
        if elev < self.min_elevation:
            return None

        # 信道模型
        distance    = math.hypot(d_ground, STARLINK_ALTITUDE)
        fading_gain = rician_fading_gain(K=10)
        snr_linear  = (self.transmit_power * fading_gain) / (distance**2 * noise_power)

        # 原始指标
        R   = self.bandwidth * math.log2(1 + snr_linear)
        t   = packet_size / R + distance / 3e8
        BER = 0.5 * math.erfc(math.sqrt(snr_linear))

        return R, t, BER


#########################
# 基站类：为每个基站设置个性化参数
#########################
class BaseStation:
    def __init__(self, bs_id, position, bandwidth, transmit_power):
        self.G_tr = None
        self.bs_id = bs_id
        self.position = np.array(position)
        self.bandwidth = bandwidth
        self.transmit_power = transmit_power
        G_tr_bs_db = 15  # dBi
        self.G_tr = 10 ** (G_tr_bs_db / 10)

    def compute_performance(self, user):
        dist = np.linalg.norm(user.pos - self.position)
        if dist > BS_COVERAGE:
            return None  # 超出覆盖范围
        # 对于基站，设定 Rician 衰落 K_bs=5
        K_bs = 5
        fading_gain = rician_fading_gain(K_bs)
        snr_linear = (self.transmit_power * fading_gain) / (dist ** 2 * noise_power)
        R = self.bandwidth * math.log2(1 + snr_linear)
        t_trans = packet_size / R
        t = t_trans
        BER = 0.5 * math.erfc(math.sqrt(snr_linear))
        return R, t, BER


#########################
# 环境类：增加卫星和基站列表，并修改性能计算
#########################
class STINEnv:
    def __init__(self):
        self.last_states = None

        self.users = [User(uid) for uid in range(NUM_USERS)]
        self.timestep = 0
        # 基站：利用之前的BS_positions，每个基站个性化参数可调整
        BS_positions = np.random.uniform(
            low=0, high=AREA_SIZE,
            size=(NUM_BS, 2)
        )
        self.base_stations = []

        # 自适应调整步长
        self.alpha = 0.005  # HOM 调整步长
        self.beta = 1  # TTT 调整步长 β
        # 边界
        self.MIN_HOM = 0.001
        self.MAX_HOM = 0.2
        self.MIN_TTT = 1
        self.MAX_TTT = 20
        # 用于动态微调
        self.margin = 0.2  # “过晚切换”判决阈值
        self.T_early_win = 5  # “过早切换”窗口大小
        self.late_count = 0
        self.early_count = 0
        # 在每个 User 对象上，新增 ttt_counter
        for u in self.users:
            u.ttt_counter = 0

        # 设定卫星列表，考虑 Starlink 覆盖和运动
        self.satellites = []

        self.satellites.append(
            Satellite(
                sat_id=0,
                bandwidth=STARLINK_BANDWIDTH,
                transmit_power=STARLINK_TX_POWER,
                position=(4000, 0),
                velocity=(0, 0),
                coverage_radius=STARLINK_COVERAGE_RADIUS
            )
        )
        self.satellites.append(
            Satellite(
                sat_id=1,
                bandwidth=STARLINK_BANDWIDTH,
                transmit_power=STARLINK_TX_POWER,
                position=(0, 0),
                velocity=(0, 0),
                coverage_radius=STARLINK_COVERAGE_RADIUS
            )
        )
        self.satellites.append(
            Satellite(
                sat_id=2,
                bandwidth=STARLINK_BANDWIDTH,
                transmit_power=STARLINK_TX_POWER,
                position=(4000, 4000),
                velocity=(0, 0),
                coverage_radius=STARLINK_COVERAGE_RADIUS
            )
        )

        for i, pos in enumerate(BS_positions):
            self.base_stations.append(BaseStation(bs_id=i, position=pos, bandwidth=B_bs, transmit_power=1e3))
        # # 卫星：生成 NUM_SAT 颗卫星，并设定不同参数
        # self.satellites = []
        # self.satellites.append(Satellite(sat_id=0, bandwidth=B_sat, transmit_power=1e3, position=(2000, 2000)))
        # self.satellites.append(
        #     Satellite(sat_id=1, bandwidth=B_sat * 0.9, transmit_power=1e3 * 0.95, position=(1000, 3000)))
        # self.satellites.append(
        #     Satellite(sat_id=2, bandwidth=B_sat * 1.1, transmit_power=1e3 * 1.05, position=(3000, 1000)))

        from __main__ import ACTION_DECISION_DIM
        self.action_decision_dim = ACTION_DECISION_DIM

        # early, late, wrong 三类失败计数（保留用于误判统计）
        self.ho_failures = {
            'early': 0,
            'late': 0,
            'wrong': 0
        }
        # 切换监测基准（保留旧逻辑）
        self._handover_watch = {}

    def reset(self):
        # 重建用户列表
        self.users = [User(uid) for uid in range(NUM_USERS)]
        # 重置每个 user 上的状态
        for u in self.users:
            u.ho_count = 0
            u.ttt_counter = 0
            u.want_handover = 0  # ← 清除上一次的 RL 切换意图
            # 随机初始连接
            u.conn = random.choice([0, 1])
            u.current_sat_id = 0 if u.conn == 0 else None

        self.timestep = 0

        self.ho_failures = {'early': 0, 'late': 0, 'wrong': 0}
        self._handover_watch.clear()
        self.late_count = self.early_count = 0

        return self.get_states()

    def _is_connected_bs(self, user, bs):
        if user.conn != 1:
            return False
        dists = [np.linalg.norm(b.position - user.pos) for b in self.base_stations]
        return self.base_stations[int(np.argmin(dists))].bs_id == bs.bs_id

    def _is_connected_sat(self, user, sat):
        if user.conn != 0:
            return False
        return getattr(user, 'current_sat_id', None) == sat.sat_id

    def _compute_current_E(self, user):
        """
        计算用户当前所连链路的多属性效用 E_current，静态归一化。
        """
        # 1) 拿到当前连接的原始性能
        if user.conn == 1:  # 基站
            # 找最近基站
            dists = [np.linalg.norm(bs.position - user.pos) for bs in self.base_stations]
            bs = self.base_stations[int(np.argmin(dists))]
            perf = bs.compute_performance(user)
        else:  # 卫星
            sat_id = user.current_sat_id
            perf = None
            if sat_id is not None:
                sat = next((s for s in self.satellites if s.sat_id == sat_id), None)
                perf = sat.compute_performance(user) if sat else None

        if perf is None:
            return 0.0
        R, t, BER = perf

        # 2) 静态归一化
        nR = norm_R(R)
        nT = norm_t(t)
        nB = norm_BER(BER)

        # 3) 多属性加权
        w1, w2, w3 = TRAFFIC_WEIGHTS[user.traffic_type]
        return w1 * nR + w2 * nT + w3 * nB

    def _get_candidate_utilities(self, user):
        """
        返回所有可切换候选（bs/<id> 或 sat/<id>）及其多属性效用列表，
        供 step() 中做最大效用目标选择。
        """
        cands = []

        # 基站候选
        for bs in self.base_stations:
            perf = bs.compute_performance(user)
            if perf is None: continue
            R, t, BER = perf
            E = self._compute_E_from_performance(R, t, BER, user.traffic_type)
            cands.append(('bs', bs.bs_id, E))

        # 卫星候选
        for sat in self.satellites:
            perf = sat.compute_performance(user)
            if perf is None: continue
            R, t, BER = perf
            E = self._compute_E_from_performance(R, t, BER, user.traffic_type)
            cands.append(('sat', sat.sat_id, E))

        return cands

    def _compute_E_from_performance(self, R, t, BER, traffic_type):
        """
        将 (R,t,BER) → 多属性效用 E 的公共函数，用于候选列表和当前链路。
        """
        nR = norm_R(R)
        nT = norm_t(t)
        nB = norm_BER(BER)
        w1, w2, w3 = TRAFFIC_WEIGHTS[traffic_type]
        return w1 * nR + w2 * nT + w3 * nB

    def get_states(self):
        """
        返回所有用户的状态矩阵，shape=(NUM_USERS, 11):
          [ rem_time_sat, chan_sat, hist_sat, elev,
            rem_time_bs,  d_bs,     chan_bs,
            hist_utility,  cur_conn,
            speed_norm,    cur_R_norm ]
        """
        states = []
        for user in self.users:
            # —— 基站信息 —— #
            dists_bs = [np.linalg.norm(bs.position - user.pos) for bs in self.base_stations]
            bs_idx = int(np.argmin(dists_bs))
            bs = self.base_stations[bs_idx]
            d_bs = dists_bs[bs_idx]

            # 计算剩余驻留时间
            v_vec = np.array([math.cos(user.direction), math.sin(user.direction)])
            radial = bs.position - user.pos
            cos_thet = np.dot(v_vec, radial) / (np.linalg.norm(radial) + 1e-6)
            rem_time_bs = ((BS_COVERAGE - d_bs) / (user.speed * cos_thet)
                           if cos_thet > 0 and user.speed > 0 else 0.0)

            # 归一化信道质量 (速率/带宽)
            perf_bs = bs.compute_performance(user)
            chan_bs = perf_bs[0] / bs.bandwidth if perf_bs else 0.0

            # —— 卫星信息 —— #
            visible = [(s, s.compute_performance(user)) for s in self.satellites]
            visible = [(s, p) for s, p in visible if p is not None]

            if visible:
                sat, (R_sat, t_sat, BER_sat) = max(visible, key=lambda x: x[1][0])
                horiz = np.linalg.norm(user.pos - sat.position)
                elev = math.degrees(math.atan2(STARLINK_ALTITUDE, horiz))

                radial_sat = sat.position - user.pos
                cos_theta = np.dot(v_vec, radial_sat) / (np.linalg.norm(radial_sat) + 1e-6)
                rem_time_sat = ((sat.coverage_radius - horiz) / (user.speed * cos_theta)
                                if cos_theta > 0 and user.speed > 0 else 0.0)
                chan_sat = R_sat / sat.bandwidth
            else:
                rem_time_sat = chan_sat = elev = 0.0

            # —— 拼状态 —— #
            hist_u = user.hist_utility
            cur_conn = user.conn

            # 新增：速度与当前链路吞吐归一化
            speed_norm = user.speed / SPEED_MAX
            # cur_R_norm 与 chan_xx 一致
            cur_R_norm = chan_bs if cur_conn == 1 else chan_sat

            state = np.concatenate([
                [rem_time_sat, chan_sat, user.hist_sat_channel, elev],
                [rem_time_bs, d_bs, chan_bs],
                [hist_u, cur_conn],
                [speed_norm, cur_R_norm]
            ])
            states.append(state)

        self.last_states = np.array(states, dtype=np.float32)
        return self.last_states



    def get_candidates(self):
        # 提取 candidate 逻辑，供外部调用
        cand_list = []
        for u in self.users:
            cand = []
            for bs in self.base_stations:
                if bs.compute_performance(u) is not None:
                    cand.append(('bs', bs.bs_id))
            for sat in self.satellites:
                if sat.compute_performance(u) is not None:
                    cand.append(('sat', sat.sat_id))
            # 确保非空
            if not cand:
                if u.conn ==1:
                    cand.append(("bs",0))
                else:
                    cand.append(('sat', self.satellites[0].sat_id))
            cand_list.append(cand)
        return cand_list

    def step(self, actions):
        """
        迈一步：根据 RL 决策 actions（每个用户 0=保持、1=切换）执行切换策略，
        切换逻辑符合 3GPP Event A3（Offset + TTT），目标按最大多属性效用选择，
        并统计切换次数、误判次数和奖励。
        """
        # —— 1) 流量产生 & 位置更新 —— #
        for u in self.users:
            u.generate_traffic()
            u.update_position(dt=1.0)
        for sat in self.satellites:
            sat.update_position(dt=0)

        # —— 2) 当前效用 & 候选链路 —— #
        E_current = [self._compute_current_E(u) for u in self.users]
        candidates = self.get_candidates()

        # —— 3) A3 差分判决：更新各 UE 的 a3_counter —— #
        R_serv_list = []
        R_nei_max_list = []
        for idx, user in enumerate(self.users):
            # 3.1 服务链路瞬时吞吐
            if user.conn == 1:
                # BS 连接
                perf = min(self.base_stations,
                           key=lambda bs: np.linalg.norm(bs.position - user.pos)
                           ).compute_performance(user)
            else:
                # SAT 连接
                sat = next(s for s in self.satellites
                           if s.sat_id == user.current_sat_id)
                perf = sat.compute_performance(user)
            R_serv = perf[0] if perf else 0.0
            R_serv_list.append(R_serv)

            # 3.2 最大邻区瞬时吞吐
            R_nei_max = 0.0
            for link_type, link_id in candidates[idx]:
                if link_type == 'bs':
                    p = self.base_stations[link_id].compute_performance(user)
                else:
                    p = next(s for s in self.satellites if s.sat_id == link_id) \
                        .compute_performance(user)
                if p:
                    R_nei_max = max(R_nei_max, p[0])
            R_nei_max_list.append(R_nei_max)

            # 3.3 判差分并累积 TTT 计数
            if R_nei_max > R_serv + user.a3_offset:
                user.a3_counter += 1
            else:
                user.a3_counter = 0

        # —— 4) RL 决策意图 + A3 TTT → 执行切换 —— #
        switched_flags = [False] * NUM_USERS
        old_E_at_ho = [None] * NUM_USERS
        alt_E_at_ho = [None] * NUM_USERS
        dt_at_ho = [0] * NUM_USERS
        n_switch = 0

        for idx, user in enumerate(self.users):
            want = actions[idx]  # 0=保持,1=意图
            # 4.1 仅当意图切换且 a3_counter ≥ TTT 才发起
            if want == 1 and user.a3_counter >= user.TTT:
                # 记录误判检测基准
                old_E_at_ho[idx] = E_current[idx]
                dt_at_ho[idx] = user.a3_counter

                # 4.2 目标选择：最大多属性效用
                cand_utils = self._get_candidate_utilities(user)
                link_type, link_id, best_E = max(cand_utils, key=lambda x: x[2])
                alt_E_at_ho[idx] = best_E

                # 4.3 执行切换
                user.conn = 1 if link_type == 'bs' else 0
                user.current_sat_id = None if link_type == 'bs' else link_id
                switched_flags[idx] = True
                n_switch += 1

                # 重置 a3_counter，供下次判决
                user.a3_counter = 0

        # —— 5) 误判检测 & 自适应 HOM/TTT —— #
        n_failure = 0
        for idx, user in enumerate(self.users):
            if not switched_flags[idx]:
                continue
            old_E = old_E_at_ho[idx]
            alt_E = alt_E_at_ho[idx]
            dt = dt_at_ho[idx]

            # 过早：dt < TTT 且 alt_E < old_E
            if 0 < dt < user.TTT and alt_E < old_E:
                user.early_count += 1
                self.ho_failures['early'] += 1
                user.HOM = min(MAX_HOM, user.HOM + self.alpha)
                user.TTT = min(MAX_TTT, user.TTT + self.beta)
                n_failure += 1

            # 过晚：dt ≥ TTT 时 old_E < HOM → 应切未切
            elif dt >= user.TTT and old_E < user.HOM:
                user.late_count += 1
                self.ho_failures['late'] += 1
                user.HOM = max(MIN_HOM, user.HOM - self.alpha)
                user.TTT = max(MIN_TTT, user.TTT - self.beta)
                n_failure += 1

        # —— 6) 计算 Reward —— #
        rewards = []
        PENALTY_DISC = 0.3
        c_per_ho = 0.03
        overhead = {0: 0.1, 1: 0.03}

        for idx, user in enumerate(self.users):
            # 断连检测
            lost = (user.conn == 1 and
                    np.linalg.norm(
                        min(self.base_stations,
                            key=lambda bs: np.linalg.norm(bs.position - user.pos)
                            ).position - user.pos
                    ) > BS_COVERAGE) \
                   or (user.conn == 0 and user.current_sat_id is None)
            if lost:
                rewards.append(-PENALTY_DISC)
            else:
                E_new = self._compute_current_E(user)
                if switched_flags[idx]:
                    cost = c_per_ho + overhead[user.conn]
                    rewards.append(E_new - cost)
                else:
                    rewards.append(E_new)
            user.last_reward = rewards[-1]

        # —— 7) 更新历史信道/效用 & 时隙递增 —— #
        for idx, user in enumerate(self.users):
            user.hist_sat_channel = self.last_states[idx][1]
            user.hist_bs_channel = self.last_states[idx][5]
            user.hist_utility = rewards[idx]

        self.timestep += 1
        next_states = self.get_states()
        return next_states, rewards, n_switch, n_failure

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
            nn.Linear(hidden_dim, action_dim),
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
                 lr=1e-4,
                 gamma=0.99,
                 lam=0.95,
                 eps_clip=0.3,
                 k_epochs=4,
                 vf_coef=0.5,
                 ent_coef=0.01,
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
        dist   = Categorical(logits=logits)
        actions = dist.sample()
        log_ps  = dist.log_prob(actions)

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

            # 裁剪替代损失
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
# SAC 代理（仅决策何时切换，0=保持，1=切换）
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
# Benchmark代理：贪心和随机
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
                # 以瞬时吞吐 R 近似 RSS（亦可用 SNR 直接替换）
                metric = R
                if metric > best_metric:
                    best_metric, best_idx = metric, idx
            actions.append(best_idx)
        return actions


class MinLoadAgent:
    """
    基于最低负载的小区/卫星切换策略。
    """
    def select_actions(self, env):
        """
        返回每个用户在其候选列表中的切换目标索引。
        """
        # 统计当前负载
        bs_load = {bs.bs_id: 0 for bs in env.base_stations}
        sat_load = {sat.sat_id: 0 for sat in env.satellites}
        for u in env.users:
            if u.conn == 1:
                # 基站连接
                nearest = min(env.base_stations, key=lambda b: np.linalg.norm(b.position-u.pos))
                bs_load[nearest.bs_id] += 1
            else:
                sat_load[u.current_sat_id] += 1

        actions = []
        candidates = env.get_candidates()
        for uid, user in enumerate(env.users):
            best_idx, best_load = 0, float('inf')
            for idx, (link_type, link_id) in enumerate(candidates[uid]):
                load = bs_load[link_id] if link_type=='bs' else sat_load[link_id]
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

def plot_scenario(env, steps=600, dt=1.0):
    fig, ax = plt.subplots(figsize=(6, 6))
    # —— 绘制基站覆盖 & 位置 —— #
    for bs in env.base_stations:
        # 覆盖圈
        circle_bs = plt.Circle(bs.position, BS_COVERAGE,
                               color='orange', fill=False, linestyle='--', linewidth=1.2)
        ax.add_patch(circle_bs)
        # 基站点
        ax.plot(bs.position[0], bs.position[1], 's', color='darkorange', markersize=8, label='BS' if bs.bs_id==0 else "")

    # —— 绘制卫星覆盖 & 位置 —— #
    for sat in env.satellites:
        # 卫星覆盖圈（地面投影）
        circle_sat = plt.Circle(sat.position, STARLINK_COVERAGE_RADIUS,
                                color='skyblue', fill=False, linestyle='-.', linewidth=1.0)
        ax.add_patch(circle_sat)
        # 卫星点
        ax.plot(sat.position[0], sat.position[1], '^', color='deepskyblue', markersize=8, label='Satellite' if sat.sat_id==0 else "")

    # —— 绘制 UE 轨迹 & 连接线 —— #
    for user in env.users:
        # 初始位置和方向
        pos = user.pos.copy()
        dir = user.direction
        traj = [pos.copy()]

        # 生成轨迹
        for _ in range(steps):
            pos = pos + np.array([user.speed * math.cos(dir) * dt,
                                  user.speed * math.sin(dir) * dt])
            # 边界反射
            for i in (0, 1):
                if pos[i] < 0:
                    pos[i] = -pos[i]
                    dir = math.pi - dir
                elif pos[i] > AREA_SIZE:
                    pos[i] = 2 * AREA_SIZE - pos[i]
                    dir = math.pi - dir
            traj.append(pos.copy())
        traj = np.array(traj)

        # 轨迹颜色：基站=orange，卫星=blue
        color = 'orange' if user.conn==1 else 'blue'
        ax.plot(traj[:, 0], traj[:, 1], color=color, alpha=0.4, linewidth=1)

        # 末端到 服务节点 的连线
        end = traj[-1]
        if user.conn == 1:
            # 连到最近基站
            bs = min(env.base_stations, key=lambda b: np.linalg.norm(b.position - end))
            target = bs.position
        else:
            # 连到当前卫星投影点
            sat = next((s for s in env.satellites if s.sat_id==user.current_sat_id), None)
            target = sat.position if sat else end
        ax.plot([end[0], target[0]], [end[1], target[1]],
                color=color, linestyle=':', linewidth=0.8)

    ax.set_xlim(0, AREA_SIZE)
    ax.set_ylim(0, AREA_SIZE)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    # 合并图例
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
    """
    统一驱动所有 Agent 的训练／评估流程：
      - HPPO/SAC（RL 二元决策）：
          * 每时隙 select_actions(states) → 0/1 list
          * env.step(actions) → next_states, rewards, n_switch, n_failure
          * SAC: store_transition & update()
          * HPPO: record_reward, then update_policy() at epoch end if update_agent
      - 基线算法（MaxRSS, MinLoad, IBPSO）：
          * 每时隙 select_actions(env) → 列表 of candidate‐indices
          * env.step(actions) 同上，无学习
    """
    # 1) 固定随机种子
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # 2) 建环境 & 可视化
    env = STINEnv()
    plot_scenario(env)
    states = env.reset()

    # 3) 用于统计
    epoch_rewards = []
    epoch_switches = []
    epoch_fail_probs = []

    for epoch in range(1, NUM_EPOCHS+1):
        # 自适应调整 HOM/TTT（过早/过晚统计由 step 内部完成）
        for u in env.users:
            if u.late_count > LATE_THRESHOLD:
                u.HOM = max(MIN_HOM, u.HOM - env.alpha)
                u.TTT = max(MIN_TTT, u.TTT - env.beta)
            if u.early_count > EARLY_THRESHOLD:
                u.HOM = min(MAX_HOM, u.HOM + env.alpha)
                u.TTT = min(MAX_TTT, u.TTT + env.beta)

        # 打印示例指标
        avg_HOM = np.mean([u.HOM for u in env.users])
        avg_TTT = np.mean([u.TTT for u in env.users])
        print(f"[Epoch {epoch}] avg_HOM={avg_HOM:.3f}, avg_TTT={avg_TTT:.1f}")

        # 清零本轮 ho_failures
        env.ho_failures = {'early':0,'late':0,'wrong':0}
        if agent_type.startswith("HPPO"):
            agent.clear_memory()

        epoch_rew_list = []
        total_switches  = 0
        total_failures  = 0

        # —— 时隙循环 —— #
        for t in range(EPOCH_LENGTH):
            # 1) 获取状态或候选
            if agent_type in ("HPPO","SAC"):
                # RL agents: use state vector
                actions = agent.select_actions(states)
            else:
                # Baseline: pass env to get per-user candidate‐index decisions
                actions = agent.select_actions(env)

            # 2) 应用动作
            next_states, rewards, n_sw, n_fail = env.step(actions)

            # 3) 累计统计
            epoch_rew_list.append(np.mean(rewards))
            total_switches += n_sw
            total_failures += n_fail

            # 4) Agent 更新
            if agent_type == "SAC":
                # 每时隙存储并更新
                for i in range(NUM_USERS):
                    agent.store_transition(states[i], actions[i], rewards[i],
                                           next_states[i], done=False)
                agent.update()

            elif agent_type == "HPPO":
                # PPO/H-PPO 累积 reward
                agent.record_reward(rewards, [0]*NUM_USERS)

            # 基线无需学习

            # 5) 状态推进
            states = next_states

        # —— 时隙结束 —— #
        # HPPO 批量更新
        if agent_type == "HPPO" and update_agent:
            agent.update_policy()

        # Epoch 统计 & 打印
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

        # 更新用于 HOM/TTT 的误判计数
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
