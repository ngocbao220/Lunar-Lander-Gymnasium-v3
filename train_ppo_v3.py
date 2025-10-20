import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
from IPython.display import HTML, display, clear_output
from gymnasium.wrappers import RecordVideo
from tqdm import tqdm
import random
from torch.distributions.categorical import Categorical
import os
from matplotlib import pyplot as plt, animation, rc
import torch.nn.functional as F

# Kiểm tra môi trường
env = gym.make('LunarLander-v3')
state_space = env.observation_space.shape[0] # 8 chiều
action_space = env.action_space # 4 hành động
env = gym.make('LunarLander-v3', render_mode='rgb_array')

state_size = env.observation_space.shape[0]
action_size = env.action_space.n

# Render one episode
class EpisodeRenderer:
    def __init__(self, env, policy, video_folder="videos", render_mode="rgb_array", model_type='DQN'):
        self.env = gym.make(env.spec.id, render_mode=render_mode) if isinstance(env, gym.Env) else env
        self.policy = policy
        self.video_folder = video_folder
        self.render_mode = render_mode
        self.model_type = model_type  # Lưu type để phân biệt DQN hoặc PPO

    def run_episode(self, epsilon=0.0, record_video=False, video_name="episode"):
        """
        Chạy một tập và thu thập thông tin.
        Args:
            epsilon: Hệ số epsilon-greedy (0.0 cho chính sách tham lam).
            record_video: Lưu video nếu True.
            video_name: Tên file video.
        Returns:
            Dictionary chứa thông tin tập.
        """
        env = RecordVideo(self.env, video_folder=self.video_folder, name_prefix=video_name) if (record_video and self.video_folder != 'NONE') else self.env
        observation, _ = env.reset()
        frames = []
        done = False
        total_reward = 0

        total_fuel_penalty = 0
        main_engine_count = 0
        side_engine_count = 0

        success = False

        while not done:
            state = observation

            # Chọn hành động theo epsilon-greedy
            if np.random.rand() < epsilon:
                action = env.action_space.sample()
            else:
                # Phân biệt giữa DQN và PPO
                if self.model_type == "DQN":
                    action = self.policy.select_action(state)  # DQN trả về số nguyên
                elif self.model_type == "PPO":
                    action, _, _ = self.policy.select_action(state)  # PPO trả về tuple (action, action_prob, value)
                else:
                    raise ValueError(f"Unsupported type: {self.model_type}. Must be 'DQN' or 'PPO'.")

            try:
                observation, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
            except Exception as e:
                print(f"Error in env.step: {e}, State: {state}, Action: {action}")
                raise

            # Thu thập khung hình
            if self.render_mode == "rgb_array":
                frame = env.render()
                if frame is not None:
                    frames.append(frame)

            # Cập nhật chỉ số
            total_reward += reward
            fuel_penalty = 0.3 if action == 2 else 0.03 if action in [1, 3] else 0
            total_fuel_penalty += fuel_penalty

            if action == 2:
                main_engine_count += 1
            elif action in [1, 3]:
                side_engine_count += 1

            success = total_reward > 200

        if record_video:
            env.close()

        return {
            "frames": frames,
            "total_reward": total_reward,
            "total_fuel_penalty": total_fuel_penalty,
            "main_engine_count": main_engine_count,
            "side_engine_count": side_engine_count,
            "success": success,
        }
    
    # Hàm tạo video
    def generate_animation(self, frames):
        """
        Tạo hoạt hình từ danh sách khung hình.
        Args:
            frames: Danh sách các khung hình (numpy arrays).
        Returns:
            Hoạt hình (matplotlib.animation.FuncAnimation).
        """
        if not frames:
            print("No frames to animate")
            return None
        fig, ax = plt.subplots()
        ax.axis("off")
        img = ax.imshow(frames[0])
        
        def update(frame):
            img.set_array(frame)
            return [img]
        
        ani = animation.FuncAnimation(fig, update, frames=frames, interval=50, blit=True)

        return ani

    # Hàm hiển thị video trong Jupyter
    def display_animation(self, frames):
        """
        Args:
            frames: Danh sách các khung hình.
            save_path: Địa chỉ lưu video
        """
        ani = self.generate_animation(frames)
        if ani is not None:
            display(HTML(ani.to_jshtml()))
            plt.close()

# Hàm vẽ biểu đồ điểm thưởng
def plot_rewards(model_names, rewards_list, window_size, figsize_per_subplot=(5, 3), save_combined=True):
    """
    Vẽ biểu đồ điểm thưởng theo episode cho nhiều mô hình dưới dạng subplot.

    Args:
        model_names (list): Danh sách tên của các mô hình.
        rewards_list (list): Danh sách các danh sách phần thưởng, mỗi danh sách tương ứng với một mô hình.
        window_size (int): Kích thước cửa sổ trung bình trượt để làm mượt đường reward.
        figsize_per_subplot (tuple): Kích thước (width, height) của mỗi subplot (mặc định: (5, 3)).
        save_combined (bool): Lưu biểu đồ tổng hợp chứa tất cả subplot nếu True.

    Returns:
        Hiển thị biểu đồ với các subplot, mỗi subplot cho một mô hình.
    """
    # Kiểm tra xem số lượng model_names và rewards_list có khớp nhau không
    if len(model_names) != len(rewards_list):
        raise ValueError("Số lượng model_names và rewards_list phải giống nhau.")

    # Xác định số lượng mô hình
    num_models = len(model_names)
    
    # Tính toán số hàng và cột cho lưới subplot
    ncols = min(num_models, 3)  # Tối đa 3 cột để tránh quá chật
    nrows = (num_models + ncols - 1) // ncols  # Tính số hàng cần thiết
    
    # Tạo figure với kích thước động dựa trên số subplot
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(figsize_per_subplot[0] * ncols, figsize_per_subplot[1] * nrows))
    
    # Nếu chỉ có một mô hình, axes không phải là mảng, chuyển thành mảng để xử lý thống nhất
    if num_models == 1:
        axes = np.array([axes])
    else:
        axes = axes.flatten()

    # Lặp qua từng mô hình và danh sách reward để vẽ subplot
    for idx, (model_name, rewards) in enumerate(zip(model_names, rewards_list)):
        # Tạo danh sách episode (1, 2, ..., len(rewards))
        epochs = np.arange(1, len(rewards) + 1)
        
        # Vẽ đường reward gốc trên subplot thứ idx
        axes[idx].plot(epochs, rewards, label='Reward mỗi Episode', color='blue', linewidth=1.5)
        
        # Tính và vẽ đường trung bình trượt nếu đủ dữ liệu
        if len(rewards) >= window_size:
            moving_avg = np.convolve(rewards, np.ones(window_size)/window_size, mode='valid')
            axes[idx].plot(epochs[window_size-1:], moving_avg, label=f'Trung bình trượt {window_size} Episode', color='red', linewidth=1.5)
        
        # Đặt tiêu đề và nhãn cho subplot
        axes[idx].set_title(f"Reward cho {model_name}", fontsize=12)
        axes[idx].set_xlabel('Episode', fontsize=10)
        axes[idx].set_ylabel('Tổng Reward', fontsize=10)
        axes[idx].grid(True, linestyle='--', alpha=0.6)
        axes[idx].legend(fontsize=8)
        
        # Lưu biểu đồ riêng cho mô hình này
        output_dir = f"./images/{model_name}"
        os.makedirs(output_dir, exist_ok=True)
        plt.figure(figsize=figsize_per_subplot)
        plt.plot(epochs, rewards, label='Reward mỗi Episode', color='blue', linewidth=1.5)
        if len(rewards) >= window_size:
            plt.plot(epochs[window_size-1:], moving_avg, label=f'Trung bình trượt {window_size} Episode', color='red', linewidth=1.5)
        plt.title(f"Biểu đồ Reward cho {model_name}", fontsize=12)
        plt.xlabel('Episode', fontsize=10)
        plt.ylabel('Tổng Reward', fontsize=10)
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(f"{output_dir}/reward.png", dpi=300, bbox_inches='tight')
        plt.close()

    # Ẩn các subplot không sử dụng (nếu có)
    for idx in range(len(model_names), len(axes)):
        axes[idx].axis('off')

    # Điều chỉnh layout để tránh chồng chéo
    plt.tight_layout()

    # Lưu biểu đồ tổng hợp nếu được yêu cầu
    if save_combined:
        combined_output_dir = "./images/combined"
        os.makedirs(combined_output_dir, exist_ok=True)
        plt.savefig(f"{combined_output_dir}/combined_rewards.png", dpi=300, bbox_inches='tight')

    # Hiển thị biểu đồ tổng hợp
    plt.show()
    plt.close()

# Hàm vẽ biểu đồ mức sử dụng nhiên liệu
def plot_fuels(model_names, fuels_list, window_size, figsize_per_subplot=(5, 3), save_combined=True):
    """
    Vẽ biểu đồ mức sử dụng nhiên liệu theo episode cho nhiều mô hình dưới dạng subplot.

    Args:
        model_names (list): Danh sách tên của các mô hình.
        fuels_list (list): Danh sách các danh sách mức tiêu thụ nhiên liệu, mỗi danh sách tương ứng với một mô hình.
        window_size (int): Kích thước cửa sổ trung bình trượt để làm mượt đường nhiên liệu.
        figsize_per_subplot (tuple): Kích thước (width, height) của mỗi subplot (mặc định: (5, 3)).
        save_combined (bool): Lưu biểu đồ tổng hợp chứa tất cả subplot nếu True.

    Returns:
        Hiển thị biểu đồ với các subplot, mỗi subplot cho một mô hình.
    """
    # Kiểm tra xem số lượng model_names và fuels_list có khớp nhau không
    if len(model_names) != len(fuels_list):
        raise ValueError("Số lượng model_names và fuels_list phải giống nhau.")

    # Xác định số lượng mô hình
    num_models = len(model_names)
    
    # Tính toán số hàng và cột cho lưới subplot
    ncols = min(num_models, 3)  # Tối đa 3 cột để tránh quá chật
    nrows = (num_models + ncols - 1) // ncols  # Tính số hàng cần thiết
    
    # Tạo figure với kích thước động dựa trên số subplot
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(figsize_per_subplot[0] * ncols, figsize_per_subplot[1] * nrows))
    
    # Nếu chỉ có một mô hình, axes không phải là mảng, chuyển thành mảng để xử lý thống nhất
    if num_models == 1:
        axes = np.array([axes])
    else:
        axes = axes.flatten()

    # Lặp qua từng mô hình và danh sách nhiên liệu để vẽ subplot
    for idx, (model_name, fuels) in enumerate(zip(model_names, fuels_list)):
        # Tạo danh sách episode (1, 2, ..., len(fuels))
        episodes = np.arange(1, len(fuels) + 1)
        
        # Vẽ đường nhiên liệu gốc trên subplot thứ idx
        axes[idx].plot(episodes, fuels, label='Nhiên liệu mỗi Episode', color='blue', linewidth=1.5)
        
        # Tính và vẽ đường trung bình trượt nếu đủ dữ liệu
        if len(fuels) >= window_size:
            moving_avg = np.convolve(fuels, np.ones(window_size)/window_size, mode='valid')
            axes[idx].plot(episodes[window_size-1:], moving_avg, label=f'Trung bình trượt {window_size} Episode', color='red', linewidth=1.5)
        
        # Đặt tiêu đề và nhãn cho subplot
        axes[idx].set_title(f"Nhiên liệu cho {model_name}", fontsize=12)
        axes[idx].set_xlabel('Episode', fontsize=10)
        axes[idx].set_ylabel('Mức sử dụng nhiên liệu', fontsize=10)
        axes[idx].grid(True, linestyle='--', alpha=0.6)
        axes[idx].legend(fontsize=8)
        
        # Lưu biểu đồ riêng cho mô hình này
        output_dir = f"./images/{model_name}"
        os.makedirs(output_dir, exist_ok=True)
        plt.figure(figsize=figsize_per_subplot)
        plt.plot(episodes, fuels, label='Nhiên liệu mỗi Episode', color='blue', linewidth=1.5)
        if len(fuels) >= window_size:
            plt.plot(episodes[window_size-1:], moving_avg, label=f'Trung bình trượt {window_size} Episode', color='red', linewidth=1.5)
        plt.title(f"Biểu đồ Mức sử dụng nhiên liệu cho {model_name}", fontsize=12)
        plt.xlabel('Episode', fontsize=10)
        plt.ylabel('Mức sử dụng nhiên liệu', fontsize=10)
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(f"{output_dir}/fuels.png", dpi=300, bbox_inches='tight')
        plt.close()

    # Ẩn các subplot không sử dụng (nếu có)
    for idx in range(len(model_names), len(axes)):
        axes[idx].axis('off')

    # Điều chỉnh layout để tránh chồng chéo
    plt.tight_layout()

    # Lưu biểu đồ tổng hợp nếu được yêu cầu
    if save_combined:
        combined_output_dir = "./images/combined"
        os.makedirs(combined_output_dir, exist_ok=True)
        plt.savefig(f"{combined_output_dir}/combined_fuels.png", dpi=300, bbox_inches='tight')

    # Hiển thị biểu đồ tổng hợp
    plt.show()
    plt.close()

# Hàm đánh giá mô hình
def evaluate(model, model_name, num_episodes=100, model_type="DQN"):
    """
    Đánh giá mô hình theo các tiêu chí:
      + Điểm thưởng trung bình
      + Tỉ lệ hạ cánh thành công
      + Hiệu suất nhiên liệu
    
    Args:
        model: Mô hình
        model_name: Tên mô hình
        num_episodes: Số lượt thử
        model_type: Loại mô hình ("DQN" hoặc "PPO")
    
    Returns:
        Trả về thông tin dưới dạng dictionary theo các tiêu chí đánh giá nêu trên
    """
    env = gym.make('LunarLander-v3')
    
    total_fuel_cost = []
    successes = []
    total_rewards = []
    main_engine_uses = []
    side_engine_uses = []
    
    for _ in range(num_episodes):
        observation = env.reset()[0]
        state = observation
        done = False

        episode_reward = 0
        main_engine_use = 0
        side_engine_use = 0
        
        while not done:
            # Chọn hành động tùy theo loại mô hình
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to('mps')
            
            with torch.no_grad():
                if model_type == "DQN":
                    q_values = model.model(state_tensor)
                    action = q_values.argmax().item()
                elif model_type == "PPO":
                    action_probs, _ = model.model(state_tensor)
                    action = torch.argmax(action_probs).item()
                else:
                    raise ValueError("model_type phải là 'DQN' hoặc 'PPO'")

            # Tính nhiên liệu sử dụng
            if action == 2:
                main_engine_use += 1
            elif action in [1, 3]:
                side_engine_use += 1
            
            # Nhận thông tin trả về từ môi trường
            next_observation, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            state = next_observation
            episode_reward += reward
        
        total_fuel_cost.append(main_engine_use * 0.3 + side_engine_use * 0.03)
        main_engine_uses.append(main_engine_use)
        side_engine_uses.append(side_engine_use)

        # Định nghĩa thành công (điểm thưởng > 200)
        success = episode_reward > 200
        successes.append(success)
        total_rewards.append(episode_reward)
    
    env.close()
    
    # Tính toán thống kê
    avg_fuel_cost = np.mean(total_fuel_cost)        # Nhiên liệu sử dụng trung bình
    success_rate = np.mean(successes) * 100         # Tỉ lệ thành công
    avg_reward = np.mean(total_rewards)             # Điểm thưởng trung bình
    avg_main_engine_use = np.mean(main_engine_uses) # Động cơ chính sử dụng trung bình
    avg_side_engine_use = np.mean(side_engine_uses) # Động cơ phụ sử dụng trung bình
    
    print(f"Đánh giá mô hình: {model_name} ({model_type})")
    print(f"Số lượt thử: {num_episodes}")
    print(f"Tỉ lệ hạ cánh thành công: {success_rate:.2f}%")
    print(f"Điểm thưởng trung bình: {avg_reward:.2f}")
    print(f"Nhiên liệu sử dụng trung bình: {avg_fuel_cost:.2f}")
    print(f"Động cơ chính sử dụng trung bình: {avg_main_engine_use:.2f}")
    print(f"Động cơ phụ sử dụng trung bình: {avg_side_engine_use:.2f}")

# Hàm tạo video hiển thị trên Jupyter sau trainning
def display_animation_after_trainning(policy):
  renderer = EpisodeRenderer(env, policy=policy, video_folder='NONE')
  result = renderer.run_episode(
              epsilon=0,
              record_video=True
  )
  # Hiển thị hoạt hình của episode
  renderer.display_animation(result["frames"])

  # In thông tin về episode cuối
  tqdm.write(
    f"Success: {result['success']}, "
    f"Main Engine Uses: {result['main_engine_count']}, "
    f"Side Engine Uses: {result['side_engine_count']}, "
    f"Reward: {result['total_reward']}, "
    f"Fuel Penalty: {result['total_fuel_penalty']:.4f}"
  )


class ActorCritic(nn.Module):
    def __init__(self, state_size, action_size):
        super(ActorCritic, self).__init__()

        # Mạng chia sẻ đặc trưng giữa actor và critic
        # Gồm 2 lớp tuyến tính có LayerNorm và hàm kích hoạt Tanh
        self.shared_layers = nn.Sequential(
            nn.Linear(state_size, 256),
            nn.LayerNorm(256),
            nn.Tanh(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.Tanh()
        )
        
        # Đầu ra của actor: xác suất phân phối hành động (softmax)
        # Sử dụng thêm 1 lớp ẩn 64 đơn vị với Tanh
        self.actor = nn.Sequential(
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, action_size),
            nn.Softmax(dim=-1)  # Chuẩn hóa theo chiều hành động
        )
        
        # Đầu ra của critic: ước lượng giá trị trạng thái (scalar)
        # Cấu trúc tương tự actor, nhưng đầu ra chỉ có 1 giá trị
        self.critic = nn.Sequential(
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
        
        # Khởi tạo trọng số của tất cả các lớp tuyến tính
        self._initialize_weights()

    def _initialize_weights(self):
        # Khởi tạo trọng số cho tất cả các lớp Linear trong mạng
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # Dùng khởi tạo orthogonal để giúp ổn định quá trình học
                nn.init.orthogonal_(m.weight, gain=nn.init.calculate_gain('tanh'))
                # Bias được khởi tạo bằng 0
                nn.init.constant_(m.bias, 0)
                
    def forward(self, state):
        # Truyền trạng thái đầu vào qua mạng chia sẻ
        features = self.shared_layers(state)

        # Tính xác suất hành động từ actor
        action_probs = self.actor(features)

        # Tính giá trị trạng thái từ critic
        value = self.critic(features)

        return action_probs, value

class PPO:
    def __init__(self, state_size=8, action_size=4, gamma=0.99, clip_epsilon=0.2, learning_rate=0.0003, 
                 ppo_epochs=4, batch_size=2048, minibatch_size=64, entropy_coeff=0.01, 
                 max_grad_norm=0.5, target_kl=0.02):
        # Chọn thiết bị tính toán (GPU/CPU)
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        # Tạo model ActorCritic, đưa lên thiết bị tính toán
        self.model = ActorCritic(state_size, action_size).to(self.device)
        # Khởi tạo optimizer Adam
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        
        # Các tham số hyperparameter PPO
        self.gamma = gamma
        self.clip_epsilon = clip_epsilon
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size
        self.minibatch_size = minibatch_size
        self.entropy_coeff = entropy_coeff  # Hệ số entropy loss
        self.max_grad_norm = max_grad_norm   # Gradient clipping threshold
        self.target_kl = target_kl          # Target KL divergence for early stopping
        
        # Bộ nhớ lưu các bước trạng thái, hành động,...
        self.memory = []
        # Lưu thông tin reward, fuel, độ dài episode cho theo dõi
        self.rewards = []
        self.fuels = []
        self.episode_lengths = []

    def select_action(self, state):
        # Chuyển trạng thái thành tensor và thêm batch dim
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs, value = self.model(state)  # Lấy xác suất hành động và giá trị state
        dist = Categorical(probs)            # Tạo phân phối categorical từ xác suất
        action = dist.sample()               # Lấy mẫu hành động
        return action.item(), dist.log_prob(action).item(), value.item()

    def compute_returns(self, rewards, dones, next_value):
        # Tính giá trị return (discounted rewards) theo thuật toán Monte-Carlo backward
        returns = []
        R = next_value
        for reward, done in zip(reversed(rewards), reversed(dones)):
            R = reward + self.gamma * R * (1 - done)
            returns.insert(0, R)
        return returns

    def compute_gae(self, rewards, values, dones, next_value, gae_lambda=0.95):
        advantages = torch.zeros_like(values).to(self.device)
        gae = 0
        values = torch.cat([values, torch.tensor([next_value]).to(self.device)])  # Already a tensor

        for step in reversed(range(len(rewards))):
            delta = rewards[step] + self.gamma * values[step + 1] * (1 - dones[step]) - values[step]
            gae = delta + self.gamma * gae_lambda * (1 - dones[step]) * gae
            advantages[step] = gae
        
        return advantages

    def learn(self):
        if len(self.memory) == 0:
            return

        # Tách dữ liệu từ bộ nhớ thành các batch tensor
        states, actions, log_probs, values, rewards, dones = zip(*self.memory)
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        old_log_probs = torch.FloatTensor(log_probs).to(self.device)
        values = torch.FloatTensor(values).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)  # Convert rewards to tensor
        dones = torch.FloatTensor(dones).to(self.device)

        with torch.no_grad():
            if len(states) > 0:
                next_value = 0 if dones[-1] else self.model(states[-1].unsqueeze(0))[1].item()
                
                advantages = self.compute_gae(
                    rewards,  # Pass as tensor
                    values,   # Pass as tensor
                    dones,    # Pass as tensor
                    next_value  # Already a scalar
                )
                advantages = advantages.to(self.device)
                
                # Tính returns từ advantages và values
                returns = advantages + values
                
                # Chuẩn hóa advantages
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Tracking để early stopping
        early_stop = False
        
        # Lặp qua các epoch học
        for epoch in range(self.ppo_epochs):
            if early_stop:
                break
                
            indices = np.arange(len(states))
            np.random.shuffle(indices)  # Trộn dữ liệu
            
            epoch_kl_divs = []
            
            # Lặp qua các minibatch
            for start in range(0, len(states), self.minibatch_size):
                end = start + self.minibatch_size
                idx = indices[start:end]
                
                batch_states = states[idx]
                batch_actions = actions[idx]
                batch_old_log_probs = old_log_probs[idx]
                batch_advantages = advantages[idx]
                batch_returns = returns[idx]

                # Tính xác suất hành động và giá trị state mới
                probs, state_values = self.model(batch_states)
                dist = Categorical(probs)
                new_log_probs = dist.log_prob(batch_actions)
                
                # Tính tỉ lệ policy mới so với policy cũ
                ratio = (new_log_probs - batch_old_log_probs).exp()
                
                # IMPROVEMENT: Tính KL divergence để early stopping
                with torch.no_grad():
                    kl_div = (batch_old_log_probs - new_log_probs).mean()
                    epoch_kl_divs.append(kl_div.item())
                
                # PPO clipping loss
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                actor_loss = -torch.min(surr1, surr2).mean()
                
                # MSE loss cho critic (Value function loss)
                critic_loss = F.mse_loss(state_values.view(-1), batch_returns)
                
                # IMPROVEMENT: Thêm entropy loss để khuyến khích exploration
                entropy_loss = dist.entropy().mean()
                
                # Tổng loss với entropy bonus
                total_loss = actor_loss + 0.5 * critic_loss - self.entropy_coeff * entropy_loss

                # Cập nhật tham số
                self.optimizer.zero_grad()
                total_loss.backward()
                
                # IMPROVEMENT: Gradient clipping để ổn định training
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.max_grad_norm)
                
                self.optimizer.step()

            # IMPROVEMENT: Early stopping nếu KL divergence quá lớn
            mean_kl = np.mean(epoch_kl_divs)
            if mean_kl > self.target_kl:
                # print(f"Early stopping at epoch {epoch+1} due to high KL divergence: {mean_kl:.4f}") 
                early_stop = True

        self.memory.clear()  # Xóa bộ nhớ sau khi học xong

    def train(self, env=gym.make('LunarLander-v3'), num_episodes=1000, max_steps=1000, policy_name="ppo_v1"):
        tqdm.write(f"Device: {self.device}")

        video_path = os.path.join('videos/', policy_name)
        os.makedirs(video_path, exist_ok=True)

        renderer = EpisodeRenderer(env, self, video_folder=video_path, model_type='PPO')

        for episode in tqdm(range(num_episodes + 1), desc="Training: "):
            state, _ = env.reset()
            episode_reward = 0
            episode_fuel = 0

            for step in range(max_steps):
                action, log_prob, value = self.select_action(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated

                # Lưu dữ liệu vào bộ nhớ
                self.memory.append((state, action, log_prob, value, reward, done))

                state = next_state
                episode_reward += reward

                fuel_penalty = 0.3 if action == 2 else 0.03 if action in [1, 3] else 0
                episode_fuel += fuel_penalty

                if done:
                    break

            self.learn()  # Cập nhật policy
            self.rewards.append(episode_reward)
            self.fuels.append(episode_fuel)
            self.episode_lengths.append(step + 1)

        # Sau khi train xong, render video 1 episode
        result = renderer.run_episode(
            epsilon=0,
            record_video=True,
            video_name=f'episode_{num_episodes}'
        )

        renderer.display_animation(result["frames"])

        tqdm.write(
            f"After training \n"
            f"Success: {result['success']}, "
            f"Main Engine Uses: {result['main_engine_count']}, "
            f"Side Engine Uses: {result['side_engine_count']}, "
            f"Reward: {result['total_reward']}, "
            f"Fuel Penalty: {result['total_fuel_penalty']:.4f}"
        )

        # Lưu model cuối cùng
        try:
            self.save_model(f"{policy_name}.pth")
            tqdm.write(f"Model saved as {policy_name}.pth")
        except Exception as e:
            tqdm.write(f"Error saving model: {e}")

        env.close()

    def save_model(self, file_name):
        # Tạo thư mục và lưu model
        output_dir = "./models/ppo/"
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, file_name)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'rewards': self.rewards,
            'fuels': self.fuels,
        }, save_path)
        print(f"Model saved to {save_path}")

    def load_model(self, file_name):
        # Tải model đã lưu từ file
        load_path = os.path.join("./models/ppo", file_name)
        if os.path.exists(load_path):
            checkpoint = torch.load(load_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.rewards = checkpoint.get('rewards', [])
            self.fuels = checkpoint.get('fuels', [])
            
            self.model.to(self.device)
            self.model.eval()
            print(f"Model loaded from {load_path}")
        else:
            raise FileNotFoundError(f"No model found at {load_path}")
          
class PPO_OPTIM(PPO):
    def __init__(self, state_size=8, action_size=4, gamma=0.99, clip_epsilon=0.2, learning_rate=3e-4, 
                 ppo_epochs=4, batch_size=2048, minibatch_size=64, entropy_coeff=0.01, gae_lambda=0.95,
                 value_loss_coef=0.5, max_grad_norm=0.5, target_kl=0.02):
        
        super().__init__(state_size, action_size, gamma, clip_epsilon, learning_rate, 
                        ppo_epochs, batch_size, minibatch_size, entropy_coeff, 
                        max_grad_norm, target_kl)
        
        # Tham số thêm cho PPO tối ưu
        self.gae_lambda = gae_lambda          # Lambda cho GAE
        self.value_loss_coef = value_loss_coef # Hệ số cho value loss

    def compute_gae(self, rewards, dones, values, next_value):
        """
        Tính Generalized Advantage Estimation (GAE)
        GAE giúp giảm variance của advantage estimates và cải thiện stability
        """
        advantages = []
        gae = 0
        values = values + [next_value]  # Thêm next_value vào cuối
        
        # Tính GAE ngược từ cuối về đầu
        for step in reversed(range(len(rewards))):
            # TD error: δ = r + γV(s') - V(s)
            delta = rewards[step] + self.gamma * values[step + 1] * (1 - dones[step]) - values[step]
            # GAE: A^GAE = δ + γλA^GAE
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[step]) * gae
            advantages.insert(0, gae)
        
        return advantages

    def learn(self):
        if len(self.memory) < self.minibatch_size:
            return

        # Tách dữ liệu từ bộ nhớ
        states, actions, log_probs, values, rewards, dones = zip(*self.memory)
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        old_log_probs = torch.FloatTensor(log_probs).to(self.device)
        values_list = list(values)
        dones_list = list(dones)

        with torch.no_grad():
            # Lấy giá trị state cuối cùng để tính GAE
            _, next_value = self.model(states[-1].unsqueeze(0))
            
            # Tính GAE advantages
            advantages = self.compute_gae(rewards, dones_list, values_list, next_value.item())
            advantages = torch.FloatTensor(advantages).to(self.device)
            
            # Returns = Advantages + Values
            values_tensor = torch.FloatTensor(values_list).to(self.device)
            returns = advantages + values_tensor
            
            # Chuẩn hóa advantages để ổn định training
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Lặp qua các epoch học
        for epoch in range(self.ppo_epochs):
            indices = np.arange(len(states))
            np.random.shuffle(indices)
            
            # Statistics for monitoring
            total_actor_loss = 0
            total_critic_loss = 0
            total_entropy = 0
            num_batches = 0
            
            # Lặp qua minibatch
            for start in range(0, len(states), self.minibatch_size):
                end = start + self.minibatch_size
                idx = indices[start:end]
                
                batch_states = states[idx]
                batch_actions = actions[idx]
                batch_old_log_probs = old_log_probs[idx]
                batch_advantages = advantages[idx]
                batch_returns = returns[idx]

                # Forward pass qua model
                probs, state_values = self.model(batch_states)
                dist = Categorical(probs)
                new_log_probs = dist.log_prob(batch_actions)
                entropy = dist.entropy().mean()

                # Tính ratio = π_new / π_old
                ratio = (new_log_probs - batch_old_log_probs).exp()

                # PPO clipped objective
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                actor_loss = -torch.min(surr1, surr2).mean()

                # Value function loss (MSE)
                critic_loss = F.mse_loss(state_values.view(-1), batch_returns)

                loss = actor_loss + self.value_loss_coef * critic_loss - self.entropy_coeff * entropy

                # Backward pass và update
                self.optimizer.zero_grad()
                loss.backward()
                
                # Gradient clipping để ổn định training
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                
                self.optimizer.step()

                # Lưu statistics
                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
                total_entropy += entropy.item()
                num_batches += 1

        self.memory.clear()

    def train(self, env=gym.make('LunarLander-v3'), num_episodes=1000, max_steps=1000, policy_name="ppo_optim"):
        """
        Training method với các cải tiến:
        - Early stopping nếu performance tốt
        - Learning rate scheduling
        - Adaptive clipping
        """
            
        tqdm.write(f"Device: {self.device}")
        tqdm.write(f"Training PPO-OPTIM với GAE lambda={self.gae_lambda}, entropy_coeff={self.entropy_coeff}")

        video_path = os.path.join('videos/', policy_name)
        os.makedirs(video_path, exist_ok=True)

        renderer = EpisodeRenderer(env, self, video_folder=video_path, model_type='PPO')
      
        # Variables for adaptive training
        best_reward = float('-inf')
        patience = 200  # Tăng patience để tránh dừng quá sớm
        no_improvement_count = 0
        tolerance = 5.0  # Tolerance cho "cải thiện"
        
        scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=200, gamma=0.95)

        for episode in tqdm(range(num_episodes + 1), desc="Training PPO-OPTIM"):
            state, _ = env.reset()
            episode_reward = 0
            episode_fuel = 0

            for step in range(max_steps):
                action, log_prob, value = self.select_action(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated

                # Lưu dữ liệu vào bộ nhớ
                self.memory.append((state, action, log_prob, value, reward, done))

                state = next_state
                episode_reward += reward

                fuel_penalty = 0.3 if action == 2 else 0.03 if action in [1, 3] else 0
                episode_fuel += fuel_penalty

                if done:
                    break

            self.learn()  # Cập nhật policy
            self.rewards.append(episode_reward)
            self.fuels.append(episode_fuel)
            self.episode_lengths.append(step + 1)

            # Learning rate scheduling
            scheduler.step()

            # Early stopping check (đã sửa)
            if len(self.rewards) >= 50:  # Tăng window size
                recent_rewards = self.rewards[-50:]
                avg_recent_reward = np.mean(recent_rewards)
            
                # Sử dụng tolerance thay vì so sánh strict
                if avg_recent_reward >= best_reward - tolerance:
                    if avg_recent_reward > best_reward:
                        best_reward = avg_recent_reward
                    no_improvement_count = 0
                    # Save best model
                    if episode > 100:
                        self.save_model(f"{policy_name}_best.pth")
                else:
                    no_improvement_count += 1
            
                # Early stopping với điều kiện mềm hơn
                if no_improvement_count >= patience and episode > 300:
                    tqdm.write(f"Early stopping at episode {episode} due to no improvement")
                    tqdm.write(f"Best average reward: {best_reward:.2f}")
                    break

        result = renderer.run_episode(
                record_video=True,
                video_name=f'episode_{num_episodes}'
                )
        renderer.display_animation(result["frames"])
                
        tqdm.write(
            f"After trainning:\n"
            f"Success: {result['success']}, "
            f"Main Engine Uses: {result['main_engine_count']}, "
            f"Side Engine Uses: {result['side_engine_count']}, "
            f"Reward: {result['total_reward']}, "
            f"Fuel Penalty: {result['total_fuel_penalty']:.4f}"
            )

        # Lưu model cuối cùng
        try:
            self.save_model(f"{policy_name}.pth")
            tqdm.write(f"Final model saved as {policy_name}.pth")
        except Exception as e:
            tqdm.write(f"Error saving model: {e}")

        env.close()
class PPO_IMPROVE(PPO_OPTIM):
    def __init__(self, state_size=8, action_size=4, gamma=0.99, clip_epsilon=0.2, learning_rate=3e-4, 
                 ppo_epochs=4, batch_size=2048, minibatch_size=64, entropy_coeff=0.01, gae_lambda=0.95,
                 value_loss_coef=0.5, max_grad_norm=0.5, target_kl=0.02):
        
        super().__init__(state_size, action_size, gamma, clip_epsilon, learning_rate, 
                        ppo_epochs, batch_size, minibatch_size, entropy_coeff, gae_lambda,
                        value_loss_coef, max_grad_norm, target_kl)
        
        # Thêm tracking cho statistics
        self.episode_stats = []

    def train(self, env=gym.make('LunarLander-v3'), num_episodes=2000, max_steps=1000, 
              policy_name="ppo_improve", FUEL_PENALTY_MAIN=0.3, FUEL_PENALTY_SIDE=0.03, 
              POSITION_PENALTY_SCALE=0.05, V_X_MAX=0.5, V_Y_MAX=0.3):
        """
        Training method với fuel penalty và position penalty như DQN
        """
        tqdm.write(f"Device: {self.device}")

        video_path = os.path.join('videos/', policy_name)
        os.makedirs(video_path, exist_ok=True)

        # Renderer để ghi lại và hiển thị episode
        renderer = EpisodeRenderer(env, self, video_folder=video_path, model_type='PPO')

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max', factor=0.8, patience=50
        )

        for episode in tqdm(range(num_episodes + 1), desc="Training PPO-IMPROVE"):
            state, _ = env.reset()

            # state[0]: Tọa độ x của tàu (khoảng cách ngang từ điểm đích, thường nằm trong khoảng [-1, 1]).
            # state[1]: Tọa độ y của tàu (độ cao so với mặt đất, thường trong khoảng [0, 1.5]).
            # state[2]: Vận tốc theo trục x (vận tốc ngang, có thể âm hoặc dương).
            # state[3]: Vận tốc theo trục y (vận tốc dọc, thường âm khi rơi xuống).
            # state[4]: Góc của tàu (góc nghiêng so với trục thẳng đứng, trong khoảng [-π, π]).
            # state[5]: Vận tốc góc (tốc độ xoay của tàu, có thể âm hoặc dương).
            # state[6]: Tiếp xúc chân trái (1 nếu chân trái chạm đất, 0 nếu không).
            # state[7]: Tiếp xúc chân phải (1 nếu chân phải chạm đất, 0 nếu không).

            episode_reward = 0
            total_fuel_penalty = 0
            landing_steps = 0

            # Thống kê cho episode hiện tại
            episode_info = {
                'main_engine_count': 0,
                'side_engine_count': 0,
                'success': False
            }

            for step in range(max_steps):
                action, log_prob, value = self.select_action(state)

                # Ghi lại số lần sử dụng động cơ
                if action == 2:
                    episode_info['main_engine_count'] += 1
                elif action in [1, 3]:
                    episode_info['side_engine_count'] += 1

                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated

                # Áp dụng hình phạt nhiên liệu và vị trí (shaped reward cho training)
                shaped_fuel_penalty = FUEL_PENALTY_MAIN if action == 2 else FUEL_PENALTY_SIDE if action in [1, 3] else 0

                # Nhiên liệu sử dụng thật (cho statistics)
                fuel_penalty = 0.3 if action == 2 else 0.03 if action in [1, 3] else 0
                total_fuel_penalty += fuel_penalty

                # Position và angle penalty
                position_penalty = POSITION_PENALTY_SCALE * (abs(state[0]) + abs(state[1]))
                angle_penalty = 0.005 * abs(state[4])

                # Shaped reward để hướng agent học nhanh hơn
                shaped_reward = reward - shaped_fuel_penalty - position_penalty - angle_penalty

                # Kiểm tra điều kiện hạ cánh ổn định
                if state[6] == 1 and state[7] == 1:  # Hai chân chạm đất
                    if (abs(state[2]) < V_X_MAX and abs(state[3]) < V_Y_MAX and 
                        abs(state[4]) < 0.2 and abs(state[0]) < 0.1 and abs(state[1]) < 0.15):
                        # vận tốc 2 bên đủ nhỏ, góc nghiêng đủ nhỏ, vị trí nằm ở giữa 2 bên cờ
                        landing_steps += 1
                        shaped_reward += 0.5
                        if landing_steps >= 10:
                            shaped_reward += 100
                            episode_info['success'] = True
                            done = True
                    else:
                        landing_steps = 0
                else:
                    landing_steps = 0

                # Lưu dữ liệu vào bộ nhớ với shaped reward
                self.memory.append((state, action, log_prob, value, shaped_reward, done))

                state = next_state
                episode_reward += reward  # Raw reward cho tracking

                if done:
                    break

            # Học từ experience
            self.learn()

            # Lưu statistics
            self.rewards.append(episode_reward)
            self.fuels.append(total_fuel_penalty)
            self.episode_lengths.append(step + 1)

            if episode % 10 == 0 and len(self.rewards) >= 10:
                    recent_avg_reward = np.mean(self.rewards[-10:])
                    scheduler.step(recent_avg_reward)

        # Render final episode
        result = renderer.run_episode(
            record_video=True,
            video_name=f'episode_{num_episodes}'
        )
        renderer.display_animation(result["frames"])

        tqdm.write(
            f"After training:\n"
            f"Success: {result['success']}, "
            f"Main Engine Uses: {result['main_engine_count']}, "
            f"Side Engine Uses: {result['side_engine_count']}, "
            f"Reward: {result['total_reward']}, "
            f"Fuel Penalty: {result['total_fuel_penalty']:.4f}"
        )

        # Lưu model cuối cùng
        try:
            self.save_model(f"{policy_name}.pth")
            tqdm.write(f"Final model saved as {policy_name}.pth")
        except Exception as e:
            tqdm.write(f"Error saving model: {e}")

        env.close()

ppo_v3 = PPO_IMPROVE(gae_lambda=0.85,        # Giảm từ 0.95
    ppo_epochs=6,           # Tăng từ 4  
    minibatch_size=128,     # Tăng từ 64
    learning_rate=1e-4,     # Giảm LR
    entropy_coeff=0.02,      # Tăng exploration
)

ppo_v3.train(policy_name='ppo_v3', num_episodes=2500)

plot_rewards(["PPO_V3"], rewards_list=[ppo_v3.rewards], figsize_per_subplot=(10,6),window_size=50)
plot_fuels(["PPO_V3"], fuels_list=[ppo_v3.fuels], figsize_per_subplot=(10, 6), window_size=50)