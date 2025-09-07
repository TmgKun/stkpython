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
NUM_EPOCHS = 500

# 信道参数（简化版）
B_sat = 10e6  # 卫星可用带宽
B_bs = 20e6  # 地基基站可用带宽
noise_power = 1e-9  # 噪声功率
packet_size = 1e6  # 每个数据包比特数

TRAFFIC_WEIGHTS = {
    "conversation": (0.0909, 0.8182, 0.0909),
    "interactive":  (0.1429, 0.1429, 0.7143),
    "streaming":    (0.7352, 0.2067, 0.0582),
    "background":   (0.1513, 0.0519, 0.7968)
}

# # 效用函数参数（权重）
# w1, w2, w3 = 0.4, 0.3, 0.3

# 参数归一化范围（可根据实际公式修改）
R_min, R_max = 0, 100e6
t_min, t_max = 0, 10
BER_min, BER_max = 1e-6, 1e-1

# 切换代价因子
k_cost = 0.1

# 用户速度范围 [0,100] km/h -> [0, 27.78] m/s
SPEED_MIN = 0
SPEED_MAX = 27.78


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

    def reset(self):
        self.users = [User(uid) for uid in range(NUM_USERS)]
        self.timestep = 0
        return self.get_states()

    def _compute_alt_E(self, user, prev_conn, new_conn,
                       R_min, R_max, t_min, t_max, ber_min, ber_max):
        """
        计算“最佳备选”链路的纯多属性效用（不含任何惩罚）。
        prev_conn: 切换前的连入类型（0=卫星，1=基站）
        new_conn:  切换后的连入类型
        归一化范围用 R_min/R_max、t_min/t_max、ber_min/ber_max
        """
        # 如果切到基站，就遍历所有基站；否则遍历所有卫星
        candidates = []
        if new_conn == 1:  # 切到基站
            for bs in self.base_stations:
                perf = bs.compute_performance(user)
                if perf is None:
                    continue
                Rb, tb, berb = perf
                # 归一化
                nR = norm_R(Rb, R_min, R_max)
                nT = norm_t(tb, t_min, t_max)
                nB = norm_BER(berb, ber_min, ber_max)
                # 加权
                w1, w2, w3 = TRAFFIC_WEIGHTS[user.traffic_type]
                candidates.append(w1 * nR + w2 * nT + w3 * nB)
        else:              # 切到卫星
            for sat in self.satellites:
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
        states = []  # 一定要是列表，才能用 append()
        for user in self.users:
            # —— 1) 地面基站部分 ——
            dists = [np.linalg.norm(bs.position - user.pos) for bs in self.base_stations]
            bs_idx = int(np.argmin(dists))
            bs = self.base_stations[bs_idx]
            d_bs = dists[bs_idx]

            # 方向 & 剩余时间
            v_vec = np.array([math.cos(user.direction), math.sin(user.direction)])
            radial_vec = bs.position - user.pos
            cos_theta = np.dot(v_vec, radial_vec) / (np.linalg.norm(radial_vec) + 1e-6)
            if cos_theta > 0 and user.speed > 0:
                rem_time_bs = (BS_COVERAGE - d_bs) / (user.speed * cos_theta)
            else:
                rem_time_bs = 0.0

            # 归一化信道状态
            perf_bs = bs.compute_performance(user)
            chan_bs = perf_bs[0] / bs.bandwidth if perf_bs is not None else 0.0
            bs_state = np.array([rem_time_bs, d_bs, chan_bs])

            # —— 2) 卫星部分 ——
            rem_time_sat = random.uniform(5 * 60, 10 * 60)
            best = [(sat, sat.compute_performance(user)) for sat in self.satellites]
            best = [(s, p) for s, p in best if p is not None]
            if best:
                sat, (R_sat, t_sat, BER_sat) = max(best, key=lambda x: x[1][0])
                chan_sat = R_sat / sat.bandwidth
                hor = np.linalg.norm(user.pos - sat.position)
                elev = math.degrees(math.atan2(STARLINK_ALTITUDE, hor))
            else:
                chan_sat, elev = 0.0, 0.0
            sat_state = np.array([rem_time_sat, chan_sat, user.hist_sat_channel, elev])

            # —— 拼成 state ——
            cur_conn = user.conn
            hist_u = user.hist_utility
            state = np.concatenate([sat_state, bs_state, [hist_u], [cur_conn]])

            states.append(state)

        # 最后一次性转换为 numpy 数组
        states = np.array(states)  # 形状 (NUM_USERS, 9)
        # 同时保存一下，供 step() 读取剩余时间 rem_time
        self.last_states = states.copy()
        return states

    def step(self, actions):

        # —— 初始化 ——
        rewards = []
        n_switch = 0
        n_failure = 0

        # —— 0) 用户先移动 ——
        for user in self.users:
            user.update_position(dt=1.0)

        # —— 1) 卫星轨迹更新 ——
        for sat in self.satellites:
            sat.update_position(dt=0.1)

        # —— 切换判定 & 成本参数 ——
        TTT = 5  # 时隙数
        QUALITY_IMPROVEMENT_THRESHOLD = 0.05
        ERRONEOUS_DIFF_THRESHOLD = 0.05
        c_per_handover = 0.05
        overhead_sat = 0.1
        overhead_bs = 0.03
        PENALTY_DISCONNECT = 0.5  # 断链惩罚

        # —— 2) 执行动作，更新连接并统计切换 ——
        switched_flags = []

        prev_conns = []
        for idx, user in enumerate(self.users):
            prev = user.conn
            act = actions[idx]
            switched = (act != prev)
            switched_flags.append(switched)
            prev_conns.append(prev)
            if switched:
                n_switch += 1
            user.conn = act

        # —— 3) 统计并发用户数（load）——
        bs_load = {bs.bs_id: 0 for bs in self.base_stations}
        sat_load = 0
        user_best_sat = {}  # uid -> sat_id

        for user in self.users:
            if user.conn == 1:

                # 连接到基站
                dists = [np.linalg.norm(bs.position - user.pos) for bs in self.base_stations]
                bs_id = int(np.argmin(dists))
                bs_load[bs_id] += 1
                user_best_sat[user.uid] = None
            else:
                # 连接到卫星
                best = []
                for sat in self.satellites:
                    perf = sat.compute_performance(user)
                    if perf:
                        best.append((sat.sat_id, perf[0]))
                if best:
                    sat_id = max(best, key=lambda x: x[1])[0]
                    sat_load += 1
                    user_best_sat[user.uid] = sat_id
                else:
                    user_best_sat[user.uid] = None

        # —— 4) 计算 raw_metrics ——
        raw_metrics = []
        disconnect_flags = [False] * len(self.users)
        T_max = 10 * 60  # 总服务时长 10 分钟（秒）
        k_B = 1.38064852e-23
        T_s = 290  # 系统温度开尔文
        c0 = 3e8  # 光速
        f_bs = 2e9  # 基站载频 2 GHz
        f_sat = 20e9  # 卫星载频 20 GHz

        for idx, user in enumerate(self.users):
            # 取剩余服务时间（需要在 get_states() 里保存到 self.last_states）
            rem_time_bs = self.last_states[idx][4]  # 第0维存地面剩余时间
            rem_time_sat = self.last_states[idx][0]  # 第4维存卫星剩余时间

            if user.conn == 1:
                # —— 地面基站分支 ——
                dists = [np.linalg.norm(bs.position - user.pos) for bs in self.base_stations]
                bs_id = int(np.argmin(dists))
                bs = self.base_stations[bs_id]
                d = np.linalg.norm(bs.position - user.pos)
                if d > BS_COVERAGE:
                    # 断链：直接标记，给个零吞吐，后面 reward 会惩罚
                    raw_metrics.append((idx, 0.0, T_max, 1.0))
                    disconnect_flags[idx] = True
                    continue

                # 分配带宽
                bw_user = bs.bandwidth / max(bs_load[bs_id], 1)
                # 路径损耗
                d = dists[bs_id]
                PL = (4 * math.pi * f_bs * d / c0) ** 2
                # C/N
                C_N = (bs.transmit_power * bs.G_tr * user.G_re_bs) / (k_B * T_s * bw_user * PL)
                # Rb_i,G
                R = (rem_time_bs / T_max) * bw_user * math.log2(1 + C_N)
                t_delay = packet_size / R if R > 1e-9 else 1.0
                BER = 0.5 * math.erfc(math.sqrt(C_N))

            else:
                # —— 卫星分支 ——
                sat_id = user_best_sat[user.uid]
                if sat_id is None:
                    R, t_delay, BER = 0, 1.0, 1.0
                else:
                    sat = next(s for s in self.satellites if s.sat_id == sat_id)
                    bw_user = sat.bandwidth / max(sat_load, 1)
                    # 地面+高度距离
                    d_ground = np.linalg.norm(user.pos - sat.position)
                    distance = math.sqrt(d_ground ** 2 + STARLINK_ALTITUDE ** 2)
                    PL = (4 * math.pi * f_sat * distance / c0) ** 2
                    C_N = (sat.transmit_power * sat.G_tr * user.G_re_sat) / (k_B * T_s * bw_user * PL)
                    R = (rem_time_sat / T_max) * bw_user * math.log2(1 + C_N)
                    t_delay = packet_size / R if R > 1e-9 else 1.0
                    BER = 0.5 * math.erfc(math.sqrt(C_N))

            raw_metrics.append((idx, R, t_delay, BER))

        # —— 5) 动态归一化 & 计算 E_list ——
        R_list = [m[1] for m in raw_metrics]
        t_list = [m[2] for m in raw_metrics]
        BER_list = [m[3] for m in raw_metrics]
        R_min, R_max = min(R_list), max(R_list)
        t_min, t_max = min(t_list), max(t_list)
        ber_min, ber_max = min(BER_list), max(BER_list)

        E_list = []
        for idx, (_, R, t_d, ber) in enumerate(raw_metrics):
            nR = norm_R(R, R_min, R_max)
            nT = norm_t(t_d, t_min, t_max)
            nB = norm_BER(ber, ber_min, ber_max)
            w1, w2, w3 = TRAFFIC_WEIGHTS[self.users[idx].traffic_type]
            E_list.append(w1 * nR + w2 * nT + w3 * nB)

        # —— 6) 记录 pending_handover（old_E, alt_E）——
        for idx, user in enumerate(self.users):
            if switched_flags[idx]:
                prev = prev_conns[idx]
                act = user.conn
                old_E = E_list[idx]
                alt_E = self._compute_alt_E(
                    user, prev, act,
                    R_min, R_max, t_min, t_max, ber_min, ber_max
                )
                self.pending_handover[user.uid] = (self.timestep, old_E, alt_E)

        # —— 7) 计算 reward ——
        rewards = []
        for idx, user in enumerate(self.users):
            if disconnect_flags[idx]:
                # 断链：直接给一个负惩罚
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

        # —— 8) 延迟窗口内判定 handover failure ——
        expired = []
        for uid, (ho_t, old_E, alt_E) in self.pending_handover.items():
            if self.timestep - ho_t >= TTT:
                new_E = E_list[uid]
                rel_gain = (new_E - old_E) / (abs(old_E) + 1e-6)
                err_diff = abs(new_E - alt_E)
                if rel_gain < QUALITY_IMPROVEMENT_THRESHOLD or err_diff > ERRONEOUS_DIFF_THRESHOLD:
                    n_failure += 1
                expired.append(uid)
        for uid in expired:
            del self.pending_handover[uid]

        # —— 9) 更新时间 & 返回 ——
        self.timestep += 1
        next_states = self.get_states()
        return next_states, rewards, n_switch, n_failure


#########################
# 性能计算函数
#########################
def compute_sat_performance(user):
    """
    根据用户状态计算卫星链路性能
    返回: (R_sat, t_sat, BER_sat)
    """

    snr_db = random.uniform(5, 15)
    snr_linear = 10 ** (snr_db / 10)
    # 香农公式计算速率
    R_sat = B_sat * math.log2(1 + snr_linear)
    # 时延：传输时延 + 固定传播时延（例如250ms），
    t_trans = packet_size / R_sat
    t_prop = 0.25  # 250ms
    t_sat = t_trans + t_prop
    # BER：BPSK理论公式
    BER_sat = 0.5 * math.erfc(math.sqrt(snr_linear))
    return R_sat, t_sat, BER_sat


def compute_bs_performance(user, pos):
    """
    根据用户位置计算地面基站链路性能
    返回: (R_bs, t_bs, BER_bs)
    """
    # 计算离最近基站距离
    dists = np.linalg.norm(BS_positions - pos, axis=1)
    min_dist = np.min(dists)

    snr_db = 15 - (min_dist / BS_COVERAGE) * 10  # 简化公式
    snr_db = max(snr_db, 0)
    snr_linear = 10 ** (snr_db / 10) if snr_db > 0 else 0.1
    R_bs = B_bs * math.log2(1 + snr_linear)
    t_bs = packet_size / R_bs if R_bs > 0 else 1.0
    BER_bs = 0.5 * math.erfc(math.sqrt(snr_linear))
    return R_bs, t_bs, BER_bs


#########################
# 强化学习模块——策略网络等
#########################
class PolicyNetwork(nn.Module):
    def __init__(self, state_dim, hidden_dim=64, action_dim=2):
        super(PolicyNetwork, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, x):
        logits = self.fc(x)
        return logits


#########################
# HPPO
#########################
class HPPOAgent:
    def __init__(self, state_dim, action_dim=2, lr=1e-4, gamma=0.99, eps_clip=0.3):
        self.policy_net = PolicyNetwork(state_dim, hidden_dim=64, action_dim=action_dim)
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.memory = []  # 存储 (state, action, reward, log_prob)

    def select_actions(self, states):
        states_tensor = torch.FloatTensor(states)
        logits = self.policy_net(states_tensor)
        m = Categorical(logits=logits)
        actions = m.sample()
        # 保存log_prob用于更新
        log_probs = m.log_prob(actions)
        self.memory.append((states, actions.numpy(), log_probs.detach().numpy()))
        return actions.numpy().tolist()

    def clear_memory(self):
        self.memory = []

    def update_policy(self, rewards):
        # rewards: list 每个时隙每个用户的奖励（平铺）
        # 此处简化：计算累计回报
        R = 0
        returns = []
        for r in rewards[::-1]:
            R = r + self.gamma * R
            returns.insert(0, R)
        returns = torch.FloatTensor(returns)
        # 拼接 memory
        all_states = []
        all_actions = []
        all_log_probs = []
        for (states, actions, log_probs) in self.memory:
            all_states.append(torch.FloatTensor(states))
            all_actions.append(torch.LongTensor(actions))
            all_log_probs.append(torch.FloatTensor(log_probs))
        states_tensor = torch.cat(all_states, dim=0)
        actions_tensor = torch.cat(all_actions, dim=0)
        old_log_probs = torch.cat(all_log_probs, dim=0)

        # 计算新log_probs
        logits = self.policy_net(states_tensor)
        m = Categorical(logits=logits)
        new_log_probs = m.log_prob(actions_tensor)

        # 计算比率
        ratio = torch.exp(new_log_probs - old_log_probs)
        # PPO剪切目标
        surr1 = ratio * returns
        surr2 = torch.clamp(ratio, 1 - self.eps_clip, 1 + self.eps_clip) * returns
        loss = -torch.min(surr1, surr2).mean()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.clear_memory()


#########################
# SAC代理
#########################
class SACAgent:
    def __init__(self, state_dim, action_dim=2, lr=1e-3):
        self.policy_net = PolicyNetwork(state_dim, hidden_dim=64, action_dim=action_dim)
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.memory = []

    def select_actions(self, states):
        states_tensor = torch.FloatTensor(states)
        logits = self.policy_net(states_tensor)
        m = Categorical(logits=logits)
        actions = m.sample()
        # 保存未 detach 的 log_probs 以便后续反向传播
        self.memory.append((states, actions.numpy(), m.log_prob(actions)))
        return actions.numpy().tolist()

    def clear_memory(self):
        self.memory = []

    def update_policy(self, rewards):
        # 展平 memory 中所有时隙的 log_probs
        flat_log_probs = []
        for (states, actions, log_probs) in self.memory:
            flat_log_probs.append(log_probs)
        flat_log_probs = torch.cat(flat_log_probs, dim=0)
        rewards_tensor = torch.FloatTensor(rewards)
        # 使用简单的策略梯度更新（注意：这并非标准 SAC 更新，仅作示例）
        loss = -torch.mean(rewards_tensor * flat_log_probs)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.clear_memory()


#########################
# Benchmark代理：贪心和随机
#########################
class GreedyAgent:
    def select_actions(self, states):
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


class RandomAgent:
    def select_actions(self, states):
        actions = []
        for _ in states:
            actions.append(random.choice([0, 1]))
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
def run_simulation(agent, env, seed, update_agent=False, agent_type="RL"):
    epoch_rewards = []
    epoch_switch_counts = []
    epoch_failure_probs = []
    states = env.reset()
    plot_scenario(env)  # 调用下方函数

    # —— 1) 固定随机种子 ——
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # —— 2) new env & reset ——
    env = STINEnv()
    states = env.reset()
    plot_scenario(env)


    for epoch in range(NUM_EPOCHS):
        all_step_rewards = []
        epoch_reward_list = []
        epoch_switch_count = 0
        epoch_failure_count = 0
        all_rewards_per_timestep = []
        for t in range(EPOCH_LENGTH):
            actions = agent.select_actions(states)
            next_states, rewards, n_switch, n_failure = env.step(actions)
            all_step_rewards.append(rewards)
            epoch_reward_list.append(np.mean(rewards))
            epoch_switch_count += n_switch
            epoch_failure_count += n_failure
            states = next_states
        if update_agent:
            flat_rewards = [r for step in all_step_rewards for r in step]
            if len(flat_rewards) != EPOCH_LENGTH * NUM_USERS:
                raise RuntimeError(f"flat_rewards 长度错误: {len(flat_rewards)} != {EPOCH_LENGTH * NUM_USERS}")
            assert len(flat_rewards) == EPOCH_LENGTH * NUM_USERS
            agent.update_policy(flat_rewards)
        epoch_avg = np.mean(epoch_reward_list)
        # 计算本 epoch 内的切换失败概率
        failure_prob = epoch_failure_count / epoch_switch_count if epoch_switch_count>0 else 0
        # if epoch_failure_count < epoch_switch_count else 1
        num_sat = sum(1 for u in env.users if u.conn == 0)
        num_bs  = NUM_USERS - num_sat
        sat_pct = num_sat / NUM_USERS
        bs_pct  = num_bs  / NUM_USERS
        print(f"Epoch {epoch+1}/{NUM_EPOCHS}, Avg Utility = {epoch_avg:.4f}, Total Switches = {epoch_switch_count}, Handover Failure Prob = {failure_prob:.4f}", f"BS % = {bs_pct:.2%}, "
            f"SAT % = {sat_pct:.2%}")
        epoch_rewards.append(epoch_avg)
        epoch_switch_counts.append(epoch_switch_count)
        epoch_failure_probs.append(failure_prob)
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
    random_agent = RandomAgent()

    print("Running HPPO Agent Simulation...")
    hppo_rewards, hppo_switches, hppo_failure_probs = run_simulation(hppo_agent, env, seed=SEED, update_agent=True,
                                                                     agent_type="HPPO")

    print("\nRunning SAC Agent Simulation...")
    sac_rewards, sac_switches, sac_failure_probs = run_simulation(sac_agent, env, seed=SEED, update_agent=True, agent_type="SAC")

    print("\nRunning Greedy Agent Simulation...")
    greedy_rewards, greedy_switches, greedy_failure_probs = run_simulation(greedy_agent, env, seed=SEED,update_agent=False,
                                                                           agent_type="Greedy")

    print("\nRunning Random Agent Simulation...")
    random_rewards, random_switches, random_failure_probs = run_simulation(random_agent, env, seed=SEED,update_agent=False,
                                                                           agent_type="Random")

    # 绘制结果：每个 epoch 的平均效用、切换次数、切换失败概率对比
    import matplotlib.pyplot as plt

    epochs = np.arange(1, NUM_EPOCHS + 1)

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 3, 1)
    plt.plot(epochs, hppo_rewards, label="HPPO")
    plt.plot(epochs, sac_rewards, label="SAC")
    plt.plot(epochs, greedy_rewards, label="Greedy")
    plt.plot(epochs, random_rewards, label="Random")
    plt.xlabel("Epoch")
    plt.ylabel("Avg Utility")
    plt.title("Average Utility per Epoch")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 3, 2)
    plt.plot(epochs, hppo_switches, label="HPPO")
    plt.plot(epochs, sac_switches, label="SAC")
    plt.plot(epochs, greedy_switches, label="Greedy")
    plt.plot(epochs, random_switches, label="Random")
    plt.xlabel("Epoch")
    plt.ylabel("Total Switches")
    plt.title("Total Switches per Epoch")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 3, 3)
    plt.plot(epochs, hppo_failure_probs, label="HPPO")
    plt.plot(epochs, sac_failure_probs, label="SAC")
    plt.plot(epochs, greedy_failure_probs, label="Greedy")
    plt.plot(epochs, random_failure_probs, label="Random")
    plt.xlabel("Epoch")
    plt.ylabel("Handover Failure Prob")
    plt.title("Handover Failure Probability")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()

