# 🌕 Lunar Lander – Deep Reinforcement Learning with Gymnasium

## 🚀 Giới thiệu  
Dự án này triển khai bài toán **LunarLander-v3** (thuộc bộ môi trường của [Gymnasium](https://gymnasium.farama.org/)) sử dụng hai thuật toán học tăng cường sâu phổ biến:  
- **Deep Q-Network (DQN)**  
- **Proximal Policy Optimization (PPO)**  

Mục tiêu là giúp tàu đổ bộ hạ cánh an toàn vào vùng trung tâm bằng cách học chính sách điều khiển tối ưu thông qua tương tác với môi trường mô phỏng.

---

## 📘 File chính  
Notebook chính của dự án:  
```
lunar_lander.ipynb
```
Bao gồm toàn bộ quy trình:  
1. Cài đặt môi trường & thư viện.  
2. Cấu hình tham số huấn luyện.  
3. Huấn luyện agent với DQN và PPO.  
4. Đánh giá & so sánh hiệu năng.  
5. Trực quan hóa kết quả (learning curves, video render).  

---

## 🧠 Thuật toán sử dụng  

### 🔹 Deep Q-Network (DQN)
- Sử dụng mạng neural sâu để xấp xỉ hàm Q-value.  
- Gồm các kỹ thuật ổn định:
  - Replay Buffer  
  - Target Network  
  - ε-greedy Exploration  
- Được tinh chỉnh (fine-tuning) các tham số:
  - Learning rate, batch size, γ (discount factor), và ε decay.  

### 🔹 Proximal Policy Optimization (PPO)
- Thuộc nhóm **Policy Gradient** hiện đại.  
- Dựa trên clipping objective giúp tối ưu ổn định.  
- Fine-tuning các siêu tham số:
  - Clip range, learning rate, số bước cập nhật policy, entropy coefficient.  

---

## ⚙️ Cấu hình môi trường  

### Yêu cầu
```bash
Python >= 3.10
gymnasium
stable-baselines3
torch
numpy
matplotlib
tqdm
```

Cài đặt nhanh:
```bash
pip install gymnasium[box2d] stable-baselines3 torch matplotlib tqdm
```

---

## 🧩 Kết quả huấn luyện  

| Thuật toán | Điểm trung bình (500 tập test) | Tỷ lệ hạ cánh thành công | Nhận xét |
|-------------|--------------------------------|----------------------------|-----------|
| **DQN** | ~250 | >95% | Ổn định, hội tụ chậm hơn PPO |
| **PPO** | ~270 | >98% | Hiệu quả, hội tụ nhanh, ít dao động |

> 🎯 Cả hai mô hình đều đạt hiệu suất **>95%** trên 500 tập kiểm tra, chứng tỏ khả năng tổng quát hóa tốt sau fine-tuning.

---

## 📊 Kết quả trực quan  

- Biểu đồ reward theo tập huấn luyện (episode reward curve).  
- So sánh DQN vs PPO.  
- Video mô phỏng hạ cánh thành công (có thể render qua Gymnasium hoặc lưu `.mp4`).  

---

## 🔍 Fine-tuning & Kết luận  

Quá trình fine-tuning tập trung vào:
- Điều chỉnh learning rate & exploration strategy (DQN).  
- Tối ưu clip range & batch size (PPO).  
- Sử dụng early stopping dựa trên moving average reward.  

**Kết luận:**  
- PPO cho hiệu năng và tốc độ hội tụ vượt trội.  
- DQN vẫn hoạt động tốt và dễ triển khai.  
- Kết hợp fine-tuning hợp lý giúp đạt kết quả ổn định và đáng tin cậy.

---

## 👨‍💻 Tác giả  
**Tên:** Bao-Trinh Tuan Ngoc  
**Liên hệ:** ngocbaotrinhtuan@gmail.com
**Năm thực hiện:** 2024
