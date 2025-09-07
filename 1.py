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
AREA_SIZE = 4000  # 单位：m，场景大小4km*4km
NUM_USERS = 40
NUM_BS = 4
BS_COVERAGE = 1000  # 单位：m

# Starlink 卫星典型参数
STARLINK_ALTITUDE = 550e3       # 550 km
STARLINK_COVERAGE_RADIUS = 350e3  # 350 km，即350,000 m
STARLINK_MIN_ELEVATION = 30     # 最低仰角 30°
# 卫星发射功率和带宽（示例值）
STARLINK_BANDWIDTH = 20e6
STARLINK_TX_POWER = 1e2

# 基站位置（设定在4个区域中心附近）
BS_positions = np.random.uniform(
    low=0, high=AREA_SIZE,
    size=(NUM_BS, 2)
)

# 卫星参数（假设3颗卫星始终可见，最低仰角30°）
NUM_SAT = 3

# 时间参数
EPOCH_LENGTH = 600  # 每个epoch时隙数（秒）
NUM_EPOCHS = 100

# 信道参数（简化版）
B_sat = STARLINK_BANDWIDTH  # 卫星可用带宽
B_bs = 20e6  # 地基基站可用带宽
noise_power = 1e-9  # 噪声功率
packet_size = 1e6  # 每个数据包比特数

TRAFFIC_WEIGHTS = {
    "conversation": (0.0909, 0.8182, 0.0909),
    "interactive":  (0.1429, 0.1429, 0.7143),
    "streaming":    (0.7352, 0.2067, 0.0582),
    "background":   (0.1513, 0.0519, 0.7968)
}

# 参数归一化范围（可根据实际公式修改）
R_min, R_max = 0, 100e6
t_min, t_max = 0, 10
BER_min, BER_max = 1e-6, 1e-1

# 切换代价因子
k_cost = 0.1

# 用户速度范围 [0,100] km/h -> [0, 27.78] m/s
SPEED_MIN = 0
SPEED_MAX = 27.78

# 当“过晚切换”计数超过这个值时，就放宽触发条件
LATE_THRESHOLD   = 10
# 当“过早切换”计数超过这个值时，就收紧触发条件
EARLY_THRESHOLD  = 10
MIN_HOM = 0.001
MAX_HOM = 0.2
MIN_TTT = 1
MAX_TTT = 20
LAMBDA_PKTS    = 8            # 每用户每时隙平均到达包数
PKT_SIZE_BYTES = 0.1 * 1024**2  # 0.5 MB = 0.5*2^20 bytes

#########################
# 工具函数：归一化函数
#########################
def norm_R(R, R_min_dyn, R_max_dyn):
    denom = R_max_dyn - R_min_dyn

    if denom <= 0:
        return 1.0  # 或者 np.clip((R-R_min)/1,0,1)
    return np.clip((R - R_min_dyn) / denom, 0, 1)

def norm_t(t, t_min_dyn, t_max_dyn):
    denom = t_max_dyn - t_min_dyn

    if denom <= 0:
        return 1.0
    return np.clip((t_max_dyn - t) / denom, 0, 1)

def norm_BER(BER, BER_min_dyn, BER_max_dyn):
    denom = BER_max_dyn - BER_min_dyn

    if denom <= 0:
        return 1.0
    return np.clip((BER_max_dyn - BER) / denom, 0, 1)

def rician_fading_gain(K):

    # LOS 分量
    los = np.sqrt(K / (K + 1))
    # 散射分量标准差，Rayleigh 分布的两个正态分量标准差为 sigma
    sigma = np.sqrt(1 / (2 * (K + 1)))
    # 生成两个独立高斯变量模拟散射分量
    x = np.random.normal(0, sigma)
    y = np.random.normal(0, sigma)
    scattered = np.sqrt(x**2 + y**2)
    gain = los + scattered  # 模拟幅度
    # 返回功率增益（幅度的平方）
    return gain**2



#########################
# 用户类
#########################
class User:
    def __init__(self, uid):
        # 地面 UE 接收增益
        G_re_bs_db = 0    # dBi
        # 卫星 UE 接收增益
        G_re_sat_db = 18  # dBi
        self.G_re_bs = 10 ** (G_re_bs_db / 10)
        self.G_re_sat = 10**(G_re_sat_db/10)
        self.uid = uid
        # 随机初始化位置（单位：m）
        self.pos = np.array([random.uniform(0, AREA_SIZE), random.uniform(0, AREA_SIZE)])
        self.direction = random.uniform(0, 2 * np.pi)
        self.speed = random.uniform(SPEED_MIN, SPEED_MAX)
        # 当前连接方式：0表示卫星，1表示基站
        self.conn = 0

        # 随机为用户分配业务类型
        self.traffic_type = random.choice(list(TRAFFIC_WEIGHTS.keys()))

        # 用于记录历史信道状态（简化处理）
        self.hist_sat_channel = 0.5
        self.hist_bs_channel = 0.5
        self.hist_utility=0
        self.last_reward = None  # 用于记录上个时隙的效用
        self.last_serving_quality = None
        self.last_handover_time = None
        self.new_traffic_bits = 0.0

    def generate_traffic(self):
        # 1）随机生成本时隙到达的包数
        n_pkts = np.random.poisson(LAMBDA_PKTS)

        self.new_traffic_bits = n_pkts * PKT_SIZE_BYTES

    def update_position(self, dt=1.0):
        # 直线运动
        dx = self.speed * math.cos(self.direction) * dt
        dy = self.speed * math.sin(self.direction) * dt
        self.pos += np.array([dx, dy])
        # 边界处理：反射边界
        for i in range(2):
            if self.pos[i] < 0:
                self.pos[i] = -self.pos[i]
                self.direction = np.pi - self.direction
            elif self.pos[i] > AREA_SIZE:
                self.pos[i] = 2 * AREA_SIZE - self.pos[i]
                self.direction = np.pi - self.direction

#########################
# 卫星类：为每颗卫星设置个性化参数
#########################
class Satellite:
    def __init__(self, sat_id, bandwidth, transmit_power, position, velocity, coverage_radius, min_elevation=STARLINK_MIN_ELEVATION):
        self.sat_id = sat_id
        self.bandwidth = bandwidth
        self.transmit_power = transmit_power
        self.position = np.array(position, dtype=float)  # 卫星在地面投影的位置 (x, y)
        self.velocity = np.array(velocity, dtype=float)  # 卫星地面投影速度 (vx, vy)
        self.coverage_radius = coverage_radius            # 卫星覆盖半径（米）
        self.min_elevation = min_elevation
        G_tr_sat_db = 30  # dBi
        self.G_tr = 10 ** (G_tr_sat_db / 10)

    def update_position(self, dt):
        self.position += self.velocity * dt
        # 可根据需要处理边界条件

    def compute_performance(self, user):
        # 首先判断用户是否在卫星覆盖范围内
        ground_distance = np.linalg.norm(user.pos - self.position)
        if ground_distance > self.coverage_radius:
            return None  # 用户超出覆盖范围
        altitude = STARLINK_ALTITUDE
        horizontal_distance = ground_distance
        elevation = math.degrees(math.atan2(altitude, horizontal_distance))
        if elevation < self.min_elevation:
            return None  # 仰角不满足要求
        # 计算实际距离
        distance = math.sqrt(horizontal_distance**2 + altitude**2)
        # 引入 Rician 衰落：卫星通常具有较强的直射分量，设定 K_sat=10
        K_sat = 10
        fading_gain = rician_fading_gain(K_sat)
        # 计算信噪比，乘以衰落功率增益
        snr_linear = (self.transmit_power * fading_gain) / (distance**2 * noise_power)
        R = self.bandwidth * math.log2(1 + snr_linear)
        t_trans = packet_size / R
        t_prop = distance / 3e8
        t = t_trans + t_prop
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
        snr_linear = (self.transmit_power * fading_gain) / (dist**2 * noise_power)
        R = self.bandwidth * math.log2(1 + snr_linear)
        t_trans = packet_size / R
        t = t_trans  # 这里只考虑传输时延
        BER = 0.5 * math.erfc(math.sqrt(snr_linear))
        return R, t, BER



#########################
# 环境类：增加卫星和基站列表，并修改性能计算
#########################
class STINEnv:
    def __init__(self):
        self.last_states = None
        self.pending_handover = {}
        self.users = [User(uid) for uid in range(NUM_USERS)]
        self.timestep = 0
        # 基站：利用之前的BS_positions，每个基站个性化参数可调整
        BS_positions = np.random.uniform(
            low=0, high=AREA_SIZE,
            size=(NUM_BS, 2)
        )
        self.base_stations = []
        self.HOM = 0.03  # 切换阈值
        self.TTT = 5  # 时间触发
        # 用于动态微调
        self.margin = 0.2  # “过晚切换”判决阈值
        self.T_early_win = 5  # “过早切换”窗口大小
        self.late_count = 0
        self.early_count = 0
        self._handover_watch = {}  # uid -> {'t0':..., 'old_E':...}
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
                velocity=(0,0),
                coverage_radius=STARLINK_COVERAGE_RADIUS
            )
        )
        self.satellites.append(
            Satellite(
                sat_id=2,
                bandwidth=STARLINK_BANDWIDTH,
                transmit_power=STARLINK_TX_POWER,
                position=(4000, 4000),
                velocity=(0,0),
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

        # early, late, wrong 三类失败计数
        self.ho_failures = {
            'early': 0,  # 过早切换
            'late': 0,  # 过晚切换
            'wrong': 0  # 错误切换
        }
        # 用于记录每次切换的时间戳和前链路效用（old_E）
        # 格式：{ uid: {'t0': 时间戳, 'old_E': 前链路效用} }
        self._handover_watch = {}

    def reset(self):
        self.users = [User(uid) for uid in range(NUM_USERS)]
        # 重置 TTT 计数器
        for u in self.users:
            u.ttt_counter = 0
            u.conn = random.choice([0,1])
        self.timestep = 0
        self.pending_handover.clear()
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

    def _compute_current_E(self, user, R_min, R_max, t_min, t_max, ber_min, ber_max):
        """
        计算用户当前所连链路的多属性效用 U_S。
        如果 user.conn==1，则用户连在基站；否则连在卫星。
        """
        # 取用户当前连接类型
        if user.conn == 1:
            # 地面基站：找到最近的基站
            dists = [np.linalg.norm(bs.position - user.pos) for bs in self.base_stations]
            bs_idx = int(np.argmin(dists))
            bs = self.base_stations[bs_idx]
            perf = bs.compute_performance(user)
            if perf is None:
                return 0.0
            R, t, BER = perf
        else:
            # 卫星：选择当前服务卫星（需在 step() 里把 current_sat_id 赋给 user）
            sat_id = getattr(user, 'current_sat_id', None)
            if sat_id is None:
                return 0.0
            sat = next((s for s in self.satellites if s.sat_id == sat_id), None)
            perf = sat.compute_performance(user) if sat else None
            if perf is None:
                return 0.0
            R, t, BER = perf

        # 归一化
        nR = norm_R(R, R_min, R_max)
        nT = norm_t(t, t_min, t_max)
        nB = norm_BER(BER, ber_min, ber_max)
        # 按业务类型加权
        w1, w2, w3 = TRAFFIC_WEIGHTS[user.traffic_type]
        return w1 * nR + w2 * nT + w3 * nB

    def _compute_best_alt_E(self, user, R_min, R_max, t_min, t_max, ber_min, ber_max):
        """
        计算除当前服务节点外，所有基站和卫星的最大多属性效用 U_T。
        支持 BS–BS、SAT–SAT、BS–SAT、SAT–BS 切换场景。
        """
        candidates = []

        # —— 基站候选（排除当前连接基站） —— #
        for bs in self.base_stations:
            if user.conn == 1:
                # 如果是当前服务的基站则跳过
                dists = [np.linalg.norm(b.position - user.pos) for b in self.base_stations]
                curr_bs = self.base_stations[int(np.argmin(dists))]
                if bs.bs_id == curr_bs.bs_id:
                    continue
            perf = bs.compute_performance(user)
            if perf is None:
                continue
            Rb, tb, berb = perf
            nR = norm_R(Rb, R_min, R_max)
            nT = norm_t(tb, t_min, t_max)
            nB = norm_BER(berb, ber_min, ber_max)
            w1, w2, w3 = TRAFFIC_WEIGHTS[user.traffic_type]
            candidates.append(w1 * nR + w2 * nT + w3 * nB)

        # —— 卫星候选（排除当前服务卫星） —— #
        for sat in self.satellites:
            if user.conn == 0:
                # 如果是当前服务的卫星则跳过
                curr_id = getattr(user, 'current_sat_id', None)
                if sat.sat_id == curr_id:
                    continue
            perf = sat.compute_performance(user)
            if perf is None:
                continue
            Rs, ts, bers = perf
            nR = norm_R(Rs, R_min, R_max)
            nT = norm_t(ts, t_min, t_max)
            nB = norm_BER(bers, ber_min, ber_max)
            w1, w2, w3 = TRAFFIC_WEIGHTS[user.traffic_type]
            candidates.append(w1 * nR + w2 * nT + w3 * nB)

        return max(candidates) if candidates else 0.0

    def get_states(self):
        """
        返回当前所有用户的状态矩阵，shape = (NUM_USERS, 9)，
        state = [rem_time_sat, chan_sat, hist_sat_channel, elevation,
                 rem_time_bs, d_bs, chan_bs,
                 hist_utility, cur_conn]
        """
        states = []
        for user in self.users:
            # —— 地面基站信息 ——
            # 找到最近基站及距离
            dists = [np.linalg.norm(bs.position - user.pos) for bs in self.base_stations]
            bs_idx = int(np.argmin(dists))
            bs = self.base_stations[bs_idx]
            d_bs = dists[bs_idx]

            # 计算剩余驻留时间
            v_vec = np.array([math.cos(user.direction), math.sin(user.direction)])
            radial = bs.position - user.pos
            cos_thet = np.dot(v_vec, radial) / (np.linalg.norm(radial) + 1e-6)
            if cos_thet > 0 and user.speed > 0:
                rem_time_bs = (BS_COVERAGE - d_bs) / (user.speed * cos_thet)
            else:
                rem_time_bs = 0.0

            # 并归一化信道质量
            perf_bs = bs.compute_performance(user)
            chan_bs = perf_bs[0] / bs.bandwidth if perf_bs is not None else 0.0
            bs_state = np.array([rem_time_bs, d_bs, chan_bs])

            # # —— 卫星信息 ——(旧)
            # # 剩余可用时间窗口
            # rem_time_sat = random.uniform(5 * 60, 10 * 60)
            # # 选最佳卫星
            # best = [(sat, sat.compute_performance(user)) for sat in self.satellites]
            # best = [(s, p) for s, p in best if p is not None]
            # if best:
            #     sat, (R_sat, t_sat, BER_sat) = max(best, key=lambda x: x[1][0])
            #     chan_sat = R_sat / sat.bandwidth
            #     horiz = np.linalg.norm(user.pos - sat.position)
            #     elev = math.degrees(math.atan2(STARLINK_ALTITUDE, horiz))
            # else:
            #     chan_sat = 0.0
            #     elev = 0.0
            # sat_state = np.array([rem_time_sat, chan_sat, user.hist_sat_channel, elev])

            # —— 卫星信息 ——
            # 1) 找到当前用户可见的所有卫星和各自性能
            visible = [(sat, sat.compute_performance(user))
                       for sat in self.satellites]
            visible = [(s, p) for s, p in visible if p is not None]

            if visible:
                # 2) 选出瞬时速率最高的那颗卫星
                sat, (R_sat, t_sat, BER_sat) = max(visible, key=lambda x: x[1][0])

                # 3) 计算水平距离与仰角
                horiz = np.linalg.norm(user.pos - sat.position)
                elev = math.degrees(math.atan2(STARLINK_ALTITUDE, horiz))

                # 4) 基于几何和速度方向计算剩余驻留时间
                #    T_d = (coverage_radius - horiz) / (v * cosθ)
                v_vec = np.array([math.cos(user.direction), math.sin(user.direction)])
                radial = sat.position - user.pos
                cos_theta = np.dot(v_vec, radial) / (np.linalg.norm(radial) + 1e-6)
                if cos_theta > 0 and user.speed > 0:
                    rem_time_sat = (sat.coverage_radius - horiz) / (user.speed * cos_theta)
                else:
                    rem_time_sat = 0.0

                # 5) 归一化瞬时速率作为信道状态
                chan_sat = R_sat / sat.bandwidth

            else:
                # 不可见时：驻留时间为 0，信道状态和仰角也置零
                rem_time_sat = 0.0
                chan_sat = 0.0
                elev = 0.0

            # 最终打包成 sat_state
            sat_state = np.array([
                rem_time_sat,  # 真实几何计算的剩余可用时间
                chan_sat,  # 归一化速率（0–1）
                user.hist_sat_channel,  # 历史信道（用于平滑）
                elev  # 当前仰角（度）
            ])

            # —— 拼接历史效用和当前连接 ——
            hist_u = user.hist_utility
            cur_conn = user.conn

            # —— 构造最终 state ——
            state = np.concatenate([
                sat_state,  # 4 dims
                bs_state,  # 3 dims
                [hist_u, cur_conn]  # 2 dims
            ])
            states.append(state)

        # 返回 numpy array
        states = np.array(states, dtype=np.float32)  # (NUM_USERS, 9)
        # 保存以供 step() 取 rem_time 等信息
        self.last_states = states.copy()
        return states

    def _dyn_norm_ranges(self):
        """
        动态计算本时刻所有用户的 R_min, R_max, t_min, t_max, ber_min, ber_max
        """
        R_list, t_list, BER_list = [], [], []
        for user in self.users:
            # —— 先看用户当前所连基站或卫星的实际性能 ——
            if user.conn == 1:
                # 地面基站
                # 找最近的基站
                dists = [np.linalg.norm(bs.position - user.pos) for bs in self.base_stations]
                bs = self.base_stations[int(np.argmin(dists))]
                perf = bs.compute_performance(user)
            else:
                # 卫星：选出所有覆盖内性能最高的一颗
                perfs = [sat.compute_performance(user) for sat in self.satellites]
                perfs = [p for p in perfs if p is not None]
                perf = max(perfs, key=lambda x: x[0]) if perfs else None

            if perf is not None:
                R, t, BER = perf
            else:
                # 无覆盖时：吞吐 0，延迟取一个大值，BER=1
                R, t, BER = 0.0, EPOCH_LENGTH, 1.0

            R_list.append(R)
            t_list.append(t)
            BER_list.append(BER)

        return (
            float(min(R_list)), float(max(R_list)),
            float(min(t_list)), float(max(t_list)),
            float(min(BER_list)), float(max(BER_list))
        )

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
                cand.append(('bs', 0) if u.conn == 1 else ('sat', self.satellites[0].sat_id))
            cand_list.append(cand)
        return cand_list

    def step(self, actions):
        """
        迈一步：根据传入的 actions（0=卫星，1=基站）执行切换策略，
        计算下一个状态、每个用户的 reward、切换次数 n_switch 和切换失败次数 n_failure。
        """

        # —— 1) 初始化 & 产生流量 & 更新位置 ——
        for u in self.users:
            u.generate_traffic()
        for user in self.users:
            user.update_position(dt=1.0)
        for sat in self.satellites:
            sat.update_position(dt=0.1)

        candidates = self.get_candidates()

        # —— (3) 根据动作索引选择链接 —— #
        prev_conns = [u.conn for u in self.users]
        new_conns = [None] * len(self.users)
        for i, u in enumerate(self.users):
            idx = actions[i]
            # 超出长度就“保持原连接”
            if idx >= len(candidates[i]):
                new_conns[i] = prev_conns[i]
            else:
                link_type, link_id = candidates[i][idx]
                if link_type == 'bs':
                    new_conns[i] = 1
                    u.current_sat_id = None
                else:
                    new_conns[i] = 0
                    u.current_sat_id = link_id

        # —— 3) 应用 new_conns 并统计切换 ——
        switched_flags = []
        n_switch = 0
        for i, user in enumerate(self.users):
            switched = (new_conns[i] != user.conn)
            switched_flags.append(switched)
            if switched:
                n_switch += 1
            user.conn = new_conns[i]
            # 记录 current_sat_id 以便后续 _compute_current_E 使用
            if user.conn == 0:
                # 选信号最好的卫星
                best = [
                    (sat.sat_id, sat.compute_performance(user)[0])
                    for sat in self.satellites
                    if sat.compute_performance(user) is not None
                ]
                user.current_sat_id = max(best, key=lambda x: x[1])[0]
            else:
                user.current_sat_id = None

        # —— 4) 负载统计 ——
        bs_load = {bs.bs_id: 0 for bs in self.base_stations}
        sat_load = 0
        user_best_sat = {}
        for user in self.users:
            if user.conn == 1:
                # 地面
                dists = [np.linalg.norm(bs.position - user.pos) for bs in self.base_stations]
                bs_id = int(np.argmin(dists))
                bs_load[bs_id] += 1
                user_best_sat[user.uid] = None
            else:
                # 卫星
                sat_id = user.current_sat_id
                if sat_id is not None:
                    sat_load += 1
                user_best_sat[user.uid] = sat_id

        # —— 5) 对所有用户计算 raw_metrics ——
        raw_metrics = []
        disconnect_flags = [False] * len(self.users)
        T_max = 10 * 60
        k_B, T_s, c0 = 1.38064852e-23, 290, 3e8
        f_bs, f_sat = 2e9, 20e9

        for idx, user in enumerate(self.users):
            rem_time_bs = self.last_states[idx][4]
            rem_time_sat = self.last_states[idx][0]

            if user.conn == 1:
                # 基站分支
                dists = [np.linalg.norm(bs.position - user.pos) for bs in self.base_stations]
                bs_id = int(np.argmin(dists))
                bs = self.base_stations[bs_id]
                d = np.linalg.norm(bs.position - user.pos)
                if d > BS_COVERAGE:
                    raw_metrics.append((idx, 0.0, T_max, 1.0))
                    disconnect_flags[idx] = True
                    continue

                bw_user = bs.bandwidth / max(bs_load[bs_id], 1)
                PL = (4 * math.pi * f_bs * d / c0) ** 2
                C_N = (bs.transmit_power * bs.G_tr * user.G_re_bs) / (k_B * T_s * bw_user * PL)
                R = (rem_time_bs / T_max) * bw_user * math.log2(1 + C_N)
                t_delay = packet_size / R if R > 1e-9 else 1.0
                BER = 0.5 * math.erfc(math.sqrt(C_N))

            else:
                # 卫星分支
                sat_id = user_best_sat[user.uid]
                if sat_id is None:
                    R, t_delay, BER = 0, 1.0, 1.0
                else:
                    sat = next(s for s in self.satellites if s.sat_id == sat_id)
                    bw_user = sat.bandwidth / max(sat_load, 1)
                    d_ground = np.linalg.norm(user.pos - sat.position)
                    distance = math.sqrt(d_ground ** 2 + STARLINK_ALTITUDE ** 2)
                    PL = (4 * math.pi * f_sat * distance / c0) ** 2
                    C_N = (sat.transmit_power * sat.G_tr * user.G_re_sat) / (k_B * T_s * bw_user * PL)
                    R = (rem_time_sat / T_max) * bw_user * math.log2(1 + C_N)
                    t_delay = packet_size / R if R > 1e-9 else 1.0
                    BER = 0.5 * math.erfc(math.sqrt(C_N))

            raw_metrics.append((idx, R, t_delay, BER))

        # —— 6) 动态归一化 & 计算 E_list ——
        R_list = [m[1] for m in raw_metrics]
        t_list = [m[2] for m in raw_metrics]
        BER_list = [m[3] for m in raw_metrics]
        R_min_, R_max_ = min(R_list), max(R_list)
        t_min_, t_max_ = min(t_list), max(t_list)
        ber_min_, ber_max_ = min(BER_list), max(BER_list)

        E_list = [0.0] * len(self.users)
        for (idx, R, t_d, ber) in raw_metrics:
            nR = norm_R(R, R_min_, R_max_)
            nT = norm_t(t_d, t_min_, t_max_)
            nB = norm_BER(ber, ber_min_, ber_max_)
            w1, w2, w3 = TRAFFIC_WEIGHTS[self.users[idx].traffic_type]
            E_list[idx] = w1 * nR + w2 * nT + w3 * nB

        # —— HO 失败检测 —— #
        def compute_link_E(user, link_type, link_id, R_min, R_max, t_min, t_max, ber_min, ber_max):
            """
            计算给定链路类型和 ID 的多属性效用 E。
            link_type: 'bs' 或 'sat'
            link_id: 基站或卫星的索引
            """
            if link_type == 'bs':
                bs = self.base_stations[link_id]
                perf = bs.compute_performance(user)
            else:
                sat = next(s for s in self.satellites if s.sat_id == link_id)
                perf = sat.compute_performance(user)
            if perf is None:
                return 0.0
            R, t, BER = perf
            nR = norm_R(R, R_min, R_max)
            nT = norm_t(t, t_min, t_max)
            nB = norm_BER(BER, ber_min, ber_max)
            w1, w2, w3 = TRAFFIC_WEIGHTS[user.traffic_type]
            return w1 * nR + w2 * nT + w3 * nB

        step_failures = 0
        for idx, user in enumerate(self.users):
            if not switched_flags[idx]:
                continue

            # 1) 取上一次步的状态与测量值
            prev_state = self.last_states[idx]
            prev_conn = prev_conns[idx]
            # 剩余驻留时间
            rem_time_src = prev_state[0] if prev_conn == 0 else prev_state[4]
            # 服务/目标链路瞬时速率估计
            R_S = prev_state[1] * STARLINK_BANDWIDTH if prev_conn == 0 else prev_state[5] * B_bs
            R_T = prev_state[5] * B_bs if prev_conn == 0 else prev_state[1] * STARLINK_BANDWIDTH

            # 动态归一化范围
            R_min_dyn, R_max_dyn, t_min_dyn, t_max_dyn, ber_min_dyn, ber_max_dyn = self._dyn_norm_ranges()

            early = late = wrong = False

            # —— Too-Early: 目标速率未超服务速率 + HOM —— #
            if R_T < R_S + self.HOM:
                self.ho_failures['early'] += 1
                early = True

            # —— Too-Late: 剩余驻留时间小于 TTT —— #
            if rem_time_src < self.TTT:
                self.ho_failures['late'] += 1
                late = True

            # —— Wrong-Cell: 目标链路效用低于其他候选 —— #
            # 计算目标链路的效用 alt_E
            # 假设切换到的 link_type, link_id 可从 actions 与 candidates 得到
            link_type, link_id = candidates[idx][actions[idx]]
            alt_E = compute_link_E(user, link_type, link_id,
                                   R_min_dyn, R_max_dyn, t_min_dyn, t_max_dyn, ber_min_dyn, ber_max_dyn)
            # 计算所有候选链路中最大的效用 best_E（排除服务链路）
            best_E = 0.0
            for (lt, lid) in candidates[idx]:
                if (lt, lid) == (link_type, link_id):
                    continue
                e = compute_link_E(user, lt, lid,
                                   R_min_dyn, R_max_dyn, t_min_dyn, t_max_dyn, ber_min_dyn, ber_max_dyn)
                best_E = max(best_E, e)
            if alt_E < best_E:
                self.ho_failures['wrong'] += 1
                wrong = True

            # 更新本时隙失败计数
            if early or late or wrong:
                step_failures += 1

            # —— 更新监测基准 —— #
            self._handover_watch[user.uid] = {
                't0': self.timestep,
                'old_E': E_list[idx]
            }
        # —— 8) reward 计算 ——
        QUALITY_IMPROVEMENT_THRESHOLD = 0.05
        ERRONEOUS_DIFF_THRESHOLD = 0.05
        c_per_handover = 0.05
        overhead_sat = 0.1
        overhead_bs = 0.03
        PENALTY_DISCONNECT = 0.5

        rewards = []
        # 本次 step （或这一时隙内所有用户）的总失败次数：
        n_failure = step_failures

        for idx, user in enumerate(self.users):
            if disconnect_flags[idx]:
                U = -PENALTY_DISCONNECT
            else:
                E = E_list[idx]
                if switched_flags[idx]:
                    cost = c_per_handover + (overhead_sat if user.conn == 0 else overhead_bs)
                    U = E - cost
                else:
                    U = E
            rewards.append(U)
            user.last_reward = U

        # 更新历史状态
        for idx, user in enumerate(self.users):
            user.hist_sat_channel = self.last_states[idx][1]
            user.hist_bs_channel = self.last_states[idx][5]
            user.hist_utility = rewards[idx]


        # —— 9) timestep 自增 & 返回 ——
        self.timestep += 1
        next_states = self.get_states()

        return next_states, rewards, n_switch, n_failure


#########################
# 性能计算函数(旧，仅留作实现过程）
#########################
# def compute_sat_performance(user, sat):
#     # 随机给个 SNR 测试值
#     snr_db = random.uniform(5, 15)
#     snr_linear = 10 ** (snr_db / 10)
#
#     # 1) 计算距离
#     d_ground = np.linalg.norm(user.pos - sat.position)      # 地面投影距离
#     distance = math.sqrt(d_ground**2 + STARLINK_ALTITUDE**2)
#
#     # 2) 速率：香农公式
#     R_sat = B_sat * math.log2(1 + snr_linear)
#
#     # 3) 传输时延
#     t_trans = packet_size / R_sat
#
#     # 4) 传播时延（光速）
#     c0 = 3e8
#     t_prop = distance / c0
#
#     # 5) 总时延
#     t_sat = t_trans + t_prop
#
#     # 6) BER（BPSK 理论）
#     BER_sat = 0.5 * math.erfc(math.sqrt(snr_linear))
#
#     return R_sat, t_sat, BER_sat
#
#
# def compute_bs_performance(user, pos):
#     """
#     根据用户位置计算地面基站链路性能
#     返回: (R_bs, t_bs, BER_bs)
#     """
#     # 计算离最近基站距离
#     dists = np.linalg.norm(BS_positions - pos, axis=1)
#     min_dist = np.min(dists)
#
#     snr_db = 15 - (min_dist / BS_COVERAGE) * 10  # 简化公式
#     snr_db = max(snr_db, 0)
#     snr_linear = 10 ** (snr_db / 10) if snr_db > 0 else 0.1
#     R_bs = B_bs * math.log2(1 + snr_linear)
#     t_bs = packet_size / R_bs if R_bs > 0 else 1.0
#     BER_bs = 0.5 * math.erfc(math.sqrt(snr_linear))
#     return R_bs, t_bs, BER_bs




#########################
# HPPO
#########################
class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=64):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
        )
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        φ = self.shared(x)
        logits = self.actor(φ)
        value  = self.critic(φ).squeeze(-1)
        return logits, value

class HPPOAgent:
    def __init__(self, state_dim, action_dim=7,
                 lr=1e-4, gamma=0.99, lam=0.95,
                 eps_clip=0.3, k_epochs=4,
                 vf_coef=0.5, ent_coef=0.1):
        # 网络 & 优化器
        self.net = ActorCritic(state_dim, action_dim).to("cpu")
        self.optimizer = optim.Adam(self.net.parameters(), lr=lr)
        # 超参
        self.gamma    = gamma
        self.lam      = lam
        self.eps_clip = eps_clip
        self.k_epochs = k_epochs
        self.vf_coef  = vf_coef
        self.ent_coef = ent_coef
        # rollout 缓存
        self.clear_memory()

    def clear_memory(self):
        self.states    = []
        self.actions   = []
        self.log_probs = []
        self.values    = []
        self.rewards   = []
        self.dones     = []

    def select_actions(self, states, masks):
        """
        states: np.ndarray or Tensor, shape=[N, state_dim]
        masks:  Tensor, shape=[N, action_dim], 1=合法 0=非法
        返回长度-N 的 Python list of 动作索引
        """
        if not torch.is_tensor(states):
            states = torch.from_numpy(states).float()
        masks = masks.bool()

        logits, values = self.net(states)
        logits = logits.masked_fill(~masks, -1e9)

        dist    = Categorical(logits=logits)
        actions = dist.sample()
        log_ps  = dist.log_prob(actions)

        # 存入缓存并切断梯度
        self.states.append(states.detach())
        self.values.append(values.detach())
        self.log_probs.append(log_ps.detach())
        self.actions.append(actions.detach())

        return actions.cpu().tolist()

    def record_reward(self, rewards, dones):
        self.rewards.append(torch.tensor(rewards, dtype=torch.float32))
        self.dones.append(torch.tensor(dones,   dtype=torch.float32))

    def compute_gae(self, last_value):
        returns, advs = [], []
        gae = 0
        values = self.values + [last_value]
        for step in reversed(range(len(self.rewards))):
            mask  = 1.0 - self.dones[step]
            delta = self.rewards[step] + self.gamma * values[step+1] * mask - values[step]
            gae   = delta + self.gamma * self.lam * mask * gae
            advs.insert(0, gae)
            returns.insert(0, gae + values[step])
        return torch.cat(returns), torch.cat(advs)

    def update_policy(self):
        # —— 1) 合并批量 & detach —— #
        states  = torch.cat(self.states)
        actions = torch.cat(self.actions)
        old_lps = torch.cat(self.log_probs)

        # —— 2) 计算最后一步 value, returns, advs —— #
        with torch.no_grad():
            _, last_value = self.net(self.states[-1])
        returns, advs = self.compute_gae(last_value)
        returns = returns.detach()
        advs    = (advs - advs.mean()) / (advs.std() + 1e-8)

        # —— 3) 多轮 PPO 更新（含 clip 命中率打印） —— #
        for _ in range(self.k_epochs):
            logits, value_pred = self.net(states)
            dist    = Categorical(logits=logits)
            new_lps = dist.log_prob(actions)
            entropy = dist.entropy().mean()

            ratio = (new_lps - old_lps).exp()

            # —— 统计 clip 命中率 —— #
            low, high = 1 - self.eps_clip, 1 + self.eps_clip
            total = ratio.numel()
            clipped = ((ratio < low) | (ratio > high)).sum().item()
            print(f"[HPPO] eps_clip={self.eps_clip:.3f}, clipped {clipped}/{total} ({clipped/total:.1%})")

            surr1 = ratio * advs
            surr2 = torch.clamp(ratio, low, high) * advs

            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss  = nn.MSELoss()(value_pred, returns)
            loss        = policy_loss + self.vf_coef*value_loss - self.ent_coef*entropy

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        # —— 4) 清空缓存 —— #
        self.clear_memory()
#########################
# SAC代理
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
        return self.net(x)  # Q(s, a) for all a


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
        logits = self.net(x)
        return logits  # unnormalized log-probabilities


class SACAgent:
    def __init__(self,
                 state_dim,
                 action_dim=2,
                 buffer_capacity=100000,
                 batch_size=256,
                 gamma=0.99,
                 tau=0.005,
                 lr=3e-4,
                 target_entropy=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Networks
        self.q1 = QNetwork(state_dim, action_dim).to(self.device)
        self.q2 = QNetwork(state_dim, action_dim).to(self.device)
        self.q1_target = QNetwork(state_dim, action_dim).to(self.device)
        self.q2_target = QNetwork(state_dim, action_dim).to(self.device)
        self.policy = PolicyNetwork(state_dim, action_dim).to(self.device)

        # Copy parameters to targets
        for t, s in zip(self.q1_target.parameters(), self.q1.parameters()):
            t.data.copy_(s.data)
        for t, s in zip(self.q2_target.parameters(), self.q2.parameters()):
            t.data.copy_(s.data)

        # Optimizers
        self.q1_opt = optim.Adam(self.q1.parameters(), lr=lr)
        self.q2_opt = optim.Adam(self.q2.parameters(), lr=lr)
        self.policy_opt = optim.Adam(self.policy.parameters(), lr=lr)

        # Entropy temperature
        self.target_entropy = -action_dim if target_entropy is None else target_entropy
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.alpha_opt = optim.Adam([self.log_alpha], lr=lr)

        # Replay buffer
        self.buffer = ReplayBuffer(buffer_capacity)
        self.batch_size = batch_size
        self.gamma = gamma
        self.tau = tau
        self.action_dim = action_dim

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def select_action(self, state, evaluate=False):
        # state: np array shape (state_dim,)
        s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        logits = self.policy(s)
        dist = Categorical(logits=logits)
        if evaluate:
            a = torch.argmax(dist.probs, dim=-1)
        else:
            a = dist.sample()
        return a.item()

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

        # Sample a batch
        state, action, reward, next_state, done = self.buffer.sample(self.batch_size)
        state = torch.FloatTensor(state).to(self.device)
        action = torch.LongTensor(action).to(self.device)
        reward = torch.FloatTensor(reward).to(self.device)
        next_state = torch.FloatTensor(next_state).to(self.device)
        done = torch.FloatTensor(done).to(self.device)

        # === Critic update ===
        # Next-state action probabilities and log-probs (batch)
        next_logits = self.policy(next_state)  # [B, A]
        next_prob = torch.softmax(next_logits, dim=1)  # [B, A]
        next_log_p = torch.log(next_prob + 1e-8)  # [B, A]

        with torch.no_grad():
            q1_next = self.q1_target(next_state)  # [B, A]
            q2_next = self.q2_target(next_state)
            q_next = torch.min(q1_next, q2_next)  # [B, A]
            # V(s') = ∑_a π(a|s') [ Q(s',a) - α log π(a|s') ]
            v_next = (next_prob * (q_next - self.alpha * next_log_p)).sum(dim=1)  # [B]
            q_target = reward + self.gamma * (1 - done) * v_next  # [B]

        # Q(s,a)
        q1_pred = self.q1(state).gather(1, action.unsqueeze(1)).squeeze(1)
        q2_pred = self.q2(state).gather(1, action.unsqueeze(1)).squeeze(1)

        # Critic losses
        q1_loss = nn.MSELoss()(q1_pred, q_target)
        q2_loss = nn.MSELoss()(q2_pred, q_target)

        self.q1_opt.zero_grad(); q1_loss.backward(); self.q1_opt.step()
        self.q2_opt.zero_grad(); q2_loss.backward(); self.q2_opt.step()

        # === Actor update ===
        logits = self.policy(state)  # [B, A]
        prob = torch.softmax(logits, dim=1)  # [B, A]
        log_p = torch.log(prob + 1e-8)  # [B, A]  防止 log0

        with torch.no_grad():
            q1_pi = self.q1(state)  # [B, A]
            q2_pi = self.q2(state)
            q_pi = torch.min(q1_pi, q2_pi)  # [B, A]

        # Policy loss: E_{a∼π}[α log π(a|s) - Q(s,a)]
        policy_loss = (prob * (self.alpha * log_p - q_pi)).sum(dim=1).mean()

        self.policy_opt.zero_grad()
        policy_loss.backward()
        self.policy_opt.step()

        # === 温度 α 更新 ===
        # 重新构造分布
        dist = Categorical(logits=logits)  # logits 是你前面 policy(state) 得到的张量
        # 采样并计算 log_prob
        a_sample = dist.sample()  # 形状 [batch_size]
        log_p_action = dist.log_prob(a_sample)  # 形状 [batch_size]
        # α 的损失
        alpha_loss = - (self.log_alpha * (log_p_action + self.target_entropy).detach()).mean()

        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        # === Soft update target critics ===
        self.soft_update(self.q1, self.q1_target)
        self.soft_update(self.q2, self.q2_target)

    def select_actions(self, states, masks=None):
        # states: numpy array of shape (NUM_USERS, state_dim)
        return [self.select_action(s) for s in states]

#########################
# Benchmark代理：贪心和随机
#########################
class GreedyAgent:
    def select_actions(self, states, masks=None):
        # 对于每个用户，比较卫星和基站的预估效用，选择效用高的
        actions = []
        for state in states:
            # 这里使用状态中的部分信息进行简单判断
            # 假设：若基站距离（state[5]）小于BS_COVERAGE，则基站可能效用较好
            bs_dist = state[5]
            if bs_dist <= BS_COVERAGE:
                actions.append(1)
            else:
                actions.append(0)
        return actions


class MaxRateAgent:
    """
    每个时隙为每个用户计算卫星和基站的瞬时速率，选择最大的链路
    """
    def select_actions(self, states, masks=None):
        # states: numpy array shape (NUM_USERS, 9)
        actions = []
        for s in states:
            # s[1] = chan_sat, s[6] = chan_bs
            R_sat_est = s[1] * STARLINK_BANDWIDTH
            R_bs_est  = s[6] * B_bs
            # 选速率更高的链路：0=卫星,1=基站
            actions.append(1 if R_bs_est > R_sat_est else 0)
        return actions

class A3Agent:
    """
    3GPP 事件 A3：当邻区（目标链路）速率 > 服务链路 速率 + HOM 并持续 TTT 时触发切换
    """
    def __init__(self, num_users, HOM=0.03, TTT=5):
        self.HOM = HOM
        self.TTT = TTT
        # 为每个用户维护一个 ttt 计数器
        self.ttt_counters = [0] * num_users

    def select_actions(self, states, masks=None):
        actions = []
        for uid, s in enumerate(states):
            prev = int(s[-1])  # 先前连接方式
            # 估计瞬时速率
            R_sat = s[1] * STARLINK_BANDWIDTH
            R_bs  = s[6] * B_bs
            # 目标链路
            target = 1 - prev
            # 速率对比
            if prev == 0:
                # 当前为卫星，目标为基站
                R_S = R_sat; R_T = R_bs
            else:
                R_S = R_bs;  R_T = R_sat
            # 事件 A3 判断
            if R_T > R_S + self.HOM:
                self.ttt_counters[uid] += 1
            else:
                self.ttt_counters[uid] = 0
            # 仅在计数器达到 TTT 后才切换
            if self.ttt_counters[uid] >= self.TTT:
                actions.append(target)
            else:
                actions.append(prev)
        return actions

# ------ 定义 plot_scenario ------
def plot_scenario(env, steps=600, dt=1.0):
    fig, ax = plt.subplots(figsize=(6, 6))
    # 绘制基站覆盖
    for bs in env.base_stations:
        circle = plt.Circle(bs.position, BS_COVERAGE, fill=False, linewidth=1.5)
        ax.add_patch(circle)
        ax.plot(bs.position[0], bs.position[1], 's')
    # 绘制 UE 轨迹
    for user in env.users:
        pos = user.pos.copy()
        dir = user.direction
        traj = [pos.copy()]
        for _ in range(steps):
            pos = pos + np.array([user.speed * math.cos(dir) * dt,
                                  user.speed * math.sin(dir) * dt])
            for i in (0, 1):
                if pos[i] < 0:
                    pos[i] = -pos[i]
                    dir = math.pi - dir
                elif pos[i] > AREA_SIZE:
                    pos[i] = 2 * AREA_SIZE - pos[i]
                    dir = math.pi - dir
            traj.append(pos.copy())
        traj = np.array(traj)
        ax.plot(traj[:,0], traj[:,1], '-', alpha=0.3)
    ax.set_xlim(0, AREA_SIZE)
    ax.set_ylim(0, AREA_SIZE)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("BS 覆盖 & UE 移动趋势")
    plt.tight_layout()
    plt.show()

#########################
# 主仿真训练流程
#########################
def run_simulation(agent, seed, update_agent=False, agent_type="RL"):
    """
    统一驱动所有 Agent 的训练／评估流程：
      - SAC：每步存 transition 并 update()
      - PPO/H-PPO：每 epoch 末一次性 batch update_policy()
      - Greedy/Random：不学习
    """
    # 1) 固定随机种子
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # 2) 新建环境并可视化初始场景
    env = STINEnv()
    plot_scenario(env)
    states = env.reset()

    # 3) 统计容器
    epoch_rewards       = []
    epoch_switch_counts = []
    epoch_failure_probs = []
    action_dim = NUM_SAT + NUM_BS

    # 4) 进入 epoch 循环
    for epoch in range(1, NUM_EPOCHS + 1):

        if env.late_count > LATE_THRESHOLD:
            env.HOM = max(MIN_HOM, env.HOM * 0.9)
            env.TTT = max(MIN_TTT, env.TTT - 1)
        # 如果“过早”事件过多，就收紧触发（HOM↑, TTT↑）
        if env.early_count > EARLY_THRESHOLD:
            env.HOM = min(MAX_HOM, env.HOM * 1.1)
            env.TTT = min(MAX_TTT, env.TTT + 1)
        print(f"[Epoch {epoch}] late={env.late_count}, early={env.early_count} → HOM={env.HOM:.3f}, TTT={env.TTT}")
        # ———— 2. 清零本轮的 ho_failures，准备重新计数 ————
        env.ho_failures = {'early':0, 'late':0, 'wrong':0}
        # 如果是 PPO/H-PPO，先清内存
        if agent_type.startswith("HPPO"):
            agent.clear_memory()


        epoch_reward_list  = []
        epoch_switch_count = 0
        epoch_failure_count= 0

        # 5) 时隙循环
        for t in range(EPOCH_LENGTH):
            # —— 1) 获得每个用户的可选链路列表 —— #
            candidates = env.get_candidates()  # List[List[('bs'|'sat', id)]], len＝NUM_USERS

            # —— 2) 让 agent 针对每个用户，在对应的候选里选动作 —— #
            # 新增：传入 candidates
            # 从环境获取每时隙候选列表
            masks = []
            for cand in env.get_candidates():  # cand_i = list of (type,id)
                mask = torch.zeros(action_dim, dtype=torch.uint8)
                for (t, idx) in cand:
                    # 假设 link_idx = satellite_id if sat else NUM_SAT + bs_id
                    link_idx = idx if t == 'sat' else NUM_SAT + idx
                    mask[link_idx] = 1
                masks.append(mask)
            masks = torch.stack(masks)  # [NUM_USERS, action_dim]
            actions = agent.select_actions(states, masks)

            # —— 3) 应用 actions —— #
            next_states, rewards, n_switch, n_failure = env.step(actions)

            # 累积统计
            epoch_reward_list.append(np.mean(rewards))
            epoch_switch_count += n_switch
            epoch_failure_count+= n_failure

            # 5.3) 根据 agent_type 做不同的学习逻辑
            if agent_type == "SAC":
                # 向 buffer 存每个用户的 transition
                for i in range(len(states)):
                    agent.store_transition(
                        state      = states[i],
                        action     = actions[i],
                        reward     = rewards[i],
                        next_state = next_states[i],
                        done       = False
                    )
                # 每步更新
                agent.update()


            elif agent_type == "HPPO":
                # PPO/H-PPO：把 rewards 累积，log_probs 已在 select_actions 存好
                agent.record_reward(rewards, [0]*NUM_USERS)

            # Greedy/Random：什么都不更新

            # 5.4) 状态前进
            states = next_states

        # —— 时隙结束 ——

        # 6) PPO/H-PPO 在 epoch 末批量更新
        if agent_type == "HPPO" and update_agent:
            # flatten rewards
            agent.update_policy()

        # 7) Epoch 统计 & 打印
        epoch_avg   = np.mean(epoch_reward_list)
        fail_prob   = (epoch_failure_count / epoch_switch_count) if epoch_switch_count>0 else 0.0
        bs_pct      = sum(1 for u in env.users if u.conn==1) / NUM_USERS
        sat_pct     = 1.0 - bs_pct

        print(f"Epoch {epoch}/{NUM_EPOCHS}, "
              f"Avg Utility = {epoch_avg:.4f}, "
              f"Total Switches = {epoch_switch_count}, "
              f"Handover Failure Prob = {fail_prob:.4f}, "
              f"BS% = {bs_pct:.2%}, SAT% = {sat_pct:.2%}")

        epoch_rewards.append(epoch_avg)
        epoch_switch_counts.append(epoch_switch_count)
        epoch_failure_probs.append(fail_prob)
        # —— 把本 epoch 累计的 ho_failures 复制到 env.late_count/early_count —— #
        env.late_count  = env.ho_failures['late']
        env.early_count = env.ho_failures['early']

    return epoch_rewards, epoch_switch_counts, epoch_failure_probs


if __name__ == "__main__":
    # 固定随机种子
    SEED = 42
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    env = STINEnv()
    state_dim = 9  # 4(sat) + 3(bs) + 1(current_conn)

    # 初始化各代理
    hppo_agent = HPPOAgent(state_dim=state_dim)
    sac_agent = SACAgent(state_dim=state_dim)
    greedy_agent = GreedyAgent()
    maxrate_agent = MaxRateAgent()
    a3_agent      = A3Agent(num_users=NUM_USERS, HOM=0.03, TTT=5)

    print("Running HPPO Agent Simulation...")
    hppo_rewards, hppo_switches, hppo_failure_probs = run_simulation(
        agent=hppo_agent,
        seed=SEED,
        update_agent=True,
        agent_type="HPPO"
    )
    print("\nRunning SAC Agent Simulation...")
    sac_rewards, sac_switches, sac_failure_probs = run_simulation(
        agent=sac_agent,
        seed=SEED,
        update_agent=True,
        agent_type="SAC"
    )

    print("\nRunning Greedy Agent Simulation...")
    greedy_rewards, greedy_switches, greedy_failure_probs = run_simulation(
        agent=greedy_agent,
        seed=SEED,
        update_agent=False,
        agent_type="Greedy"
    )

    print("\nRunning Maxrate Agent Simulation...")
    mr_rewards, mr_switches, mr_failure_probs = run_simulation(
        agent=maxrate_agent,
        seed=SEED,
        update_agent=False,
        agent_type="Random"
    )

    print("\nRunning A3 Agent Simulation...")
    a3_rewards, a3_switches, a3_failure_probs = run_simulation(
        agent=a3_agent,
        seed=SEED,
        update_agent=False,
        agent_type="Random"
    )

    # 绘制结果：每个 epoch 的平均效用、切换次数、切换失败概率对比
    import matplotlib.pyplot as plt

    epochs = np.arange(1, NUM_EPOCHS + 1)

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 3, 1)
    plt.plot(epochs, hppo_rewards, label="HPPO")
    plt.plot(epochs, sac_rewards, label="SAC")
    plt.plot(epochs, greedy_rewards, label="Greedy")
    plt.plot(epochs, mr_rewards, label="MaxRate")
    plt.plot(epochs, a3_rewards, label="A3")
    plt.xlabel("Epoch")
    plt.ylabel("Avg Utility")
    plt.title("Average Utility per Epoch")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 3, 2)
    plt.plot(epochs, hppo_switches, label="HPPO")
    plt.plot(epochs, sac_switches, label="SAC")
    plt.plot(epochs, greedy_switches, label="Greedy")
    plt.plot(epochs, mr_switches, label="MaxRate")
    plt.plot(epochs, a3_switches, label="A3")
    plt.xlabel("Epoch")
    plt.ylabel("Total Switches")
    plt.title("Total Switches per Epoch")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 3, 3)
    plt.plot(epochs, hppo_failure_probs, label="HPPO")
    plt.plot(epochs, sac_failure_probs, label="SAC")
    plt.plot(epochs, greedy_failure_probs, label="Greedy")
    plt.plot(epochs, mr_failure_probs, label="MaxRate")
    plt.plot(epochs, a3_failure_probs, label="A3")
    plt.xlabel("Epoch")
    plt.ylabel("Handover Failure Prob")
    plt.title("Handover Failure Probability")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()

