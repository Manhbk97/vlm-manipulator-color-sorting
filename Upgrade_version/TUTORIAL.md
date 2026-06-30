# Tutorial: Chạy & Cấu hình (Upgrade_version)

Hướng dẫn cách **chạy** mô phỏng và **chỉnh các tham số** (camera, partition,
motion planning, vật thể, vùng sắp xếp). Mọi đường dẫn tính từ thư mục
`/home/rgt/vlm-robot-color-sorting/Upgrade_version`.

---

## 1. Cài đặt & Chạy

### 1.1 Yêu cầu
Đã có sẵn virtualenv ở `../.venv`. Thư viện (xem `requirements.txt`):
`pybullet, numpy, torch, transformers>=4.40, pillow, matplotlib, accelerate`.

Cài (nếu cần):
```bash
cd /home/rgt/vlm-robot-color-sorting/Upgrade_version
../.venv/bin/pip install -r requirements.txt
```

### 1.2 Chạy
```bash
cd /home/rgt/vlm-robot-color-sorting/Upgrade_version
../.venv/bin/python color_sorting_vlm.py
```

Khi chạy, chọn **mode** ở menu:

| Mode | Tên | Dùng để |
|---|---|---|
| **1** | Automatic Color Sorting | tự động phân loại tất cả vật theo màu vào zone |
| **2** | Interactive Text Prompts | gõ prompt tự do (CLIP chọn vật) rồi pick/place |
| **3** | Relational Commands | lệnh nhiều vật, vd `stack all blue cubes, then put the red sphere on top` |

Ví dụ lệnh ở **mode 3** (gõ rồi Enter):
```
stack all blue cubes
put the red cube on top of the green sphere
move all blue cubes in the blue zone
```
Gõ `quit` / `exit` để thoát vòng lặp.

### 1.3 Chạy không hiển thị (headless)
Mặc định cửa sổ GUI bật (`gui_mode=True` trong `color_sorting_vlm.py`). Để chạy
ẩn (test/CI), sửa khi tạo sim:
```python
sim = VisionLanguagePandaSimulation(gui_mode=False, model_name="openai/clip-vit-base-patch32")
```

---

## 2. Bản đồ tham số (chỉnh ở đâu)

| Nhóm | File | Vị trí |
|---|---|---|
| Camera | `panda_vision_simulation.py` | `__init__` (`self.camera_*`) |
| Partition (tường) | `panda_vision_simulation.py` | `__init__` (`self.partition`) |
| Motion planning | `motion_planning.py` | hằng số đầu file + tham số hàm |
| Vật thể | `panda_vision_simulation.py` | `create_multiple_objects` (`object_configs`) |
| Vùng sắp xếp | `panda_vision_simulation.py` | `__init__` (`self.sorting_zones`) |
| Vị trí làm việc / gripper | `panda_vision_simulation.py` | `__init__` |
| Mô hình CLIP | `color_sorting_vlm.py` | đối số `model_name` |

---

## 3. Cấu hình Partition (tường ngăn bàn)

`panda_vision_simulation.py` → `__init__` → `self.partition`:

```python
self.partition = {
    'center': [0.5, 0.0, 0.65],  # [x, y, z_đáy] tâm tường trên mặt bàn
    'length': 0.6,               # chiều dài tường (dọc trục nó chạy)
    'thickness': 0.02,           # độ dày tường
    'height': 0.4,               # chiều cao tường tính từ mặt bàn
    'color': [0.5, 0.5, 0.5, 1], # màu RGBA (xám)
    'axis': 'y',                 # 'y' = tường chạy dọc Y, chia bàn theo X (near/far)
                                 # 'x' = tường chạy dọc X, chia bàn theo Y (left/right)
    'clearance': 0.05,           # khoảng hở phía trên đỉnh tường khi bay qua (m)
    'margin':    0.03,           # nới rộng vùng cấm ngang khi né (m)
}
```

| Muốn… | Chỉnh |
|---|---|
| Dời tường | `center` |
| Tường cao/thấp | `height` (xem cảnh báo bên dưới) |
| Tường dày/mỏng | `thickness` |
| Đổi hướng chia bàn | `axis` ('y'↔'x') |
| Tay bay cao hơn khi qua tường | tăng `clearance` |
| Né tường rộng hơn (an toàn hơn) | tăng `margin` |

> ⚠️ **Lưu ý chiều cao:** `height=0.4` (40cm) khá cao. Né tường (Phương án A) chỉ
> đảm bảo **đầu kẹp + vật mang** vượt đỉnh tường, không phải toàn cánh tay — khuỷu
> có thể quệt thoáng qua và in cảnh báo. Muốn an toàn hơn, đặt `height` ~`0.08–0.15`.

> Tắt tường: bỏ dòng `self.create_partition()` trong `setup_simulation()`. Khi đó
> `self._path_planner` không được tạo và `transfer_to` tự lùi về `safe_move_to_position`.

---

## 4. Cấu hình Motion Planning

`motion_planning.py` — hằng số đầu file:

```python
END_EFFECTOR_LINK = 11   # link đầu kẹp của Panda (đừng đổi trừ khi đổi robot)
NUM_ARM_JOINTS = 7       # số khớp cánh tay
R_EE = 0.05              # bán kính ước lượng của đầu kẹp khi tay RỖNG (m)
```

| Tham số | Ở đâu | Ý nghĩa / khi nào chỉnh |
|---|---|---|
| `R_EE` | đầu file | đầu kẹp "to" hơn ⇒ tăng để né tường xa hơn cả khi tay rỗng |
| `max_step` | `time_parameterize(q_list, max_step=0.05)` | bước nội suy khớp (rad). Nhỏ hơn ⇒ mượt hơn, chậm hơn |
| `settle_steps` | `execute_trajectory(..., settle_steps=10)` | số bước sim mỗi setpoint. Lớn hơn ⇒ chắc chắn hơn, chậm hơn |
| `force`, `max_velocity` | `execute_trajectory(..., force=500, max_velocity=1.0)` | lực & tốc độ khớp |
| `check_contact` | `execute_trajectory(..., check_contact=True)` | bật/tắt cảnh báo chạm tường |

Cách dùng trực tiếp (nếu viết code riêng):
```python
sim.transfer_to([x, y, z], carry_object=None)          # di chuyển tay rỗng, né tường
sim.transfer_to([x, y, z], carry_object="red_cube")    # mang vật, né tường theo cả vật
```
`carry_object` chính là chìa khoá để Path nới vùng cấm theo kích thước vật
(cơ chế *attach* mượn từ MoveIt Task Constructor).

---

## 5. Cấu hình Camera

`panda_vision_simulation.py` → `__init__`:

```python
self.camera_position = [0.8, 0.0, 1.2]  # vị trí "mắt" camera tổng hợp
self.camera_target   = [0.5, 0.0, 0.65] # điểm camera nhìn vào (tâm bàn)
self.camera_width  = 800                # độ phân giải ngang
self.camera_height = 480                # độ phân giải dọc
```

| Muốn… | Chỉnh |
|---|---|
| Dời camera | `camera_position` |
| Đổi điểm nhìn | `camera_target` |
| Ảnh nét hơn | tăng `camera_width/height` (giữ tỉ lệ) |
| Góc nhìn (FOV) | `fov` trong `capture_camera_image` (mặc định 90°) |
| Nhìn từ trên xuống | `camera_position=[0.5,0,1.5]`, `target=[0.5,0,0.65]`, đổi `cameraUpVector` thành `[1,0,0]` |

> Camera GUI (chỉ để xem) khác camera tổng hợp (sinh ảnh cho CLIP). Đổi góc xem
> GUI ở `setup_camera()` (`resetDebugVisualizerCamera`).

---

## 6. Cấu hình Vật thể & Vùng sắp xếp

### 6.1 Vật thể — `create_multiple_objects()` → `object_configs`
Thêm/sửa một phần tử:
```python
{
    'name': 'blue_cube_4',
    'shape': 'cube',                       # 'cube' | 'sphere' | 'cylinder'
    'position': [0.55, 0.15, table_surface_z],
    'color': [0, 0, 1, 1],                 # RGBA
    'size': object_size,                   # cạnh/đường kính (m)
}
```
> Màu phải khớp bảng ở `filter_objects_by_attributes` (`red/green/blue/yellow`)
> để lệnh quan hệ nhận diện được. Đặt `position` để tránh trùng chỗ tường.

### 6.2 Vùng — `self.sorting_zones` trong `__init__`
```python
'red_zone': {
    'position': [-0.1, 0.3, 0.65],  # tâm zone
    'color':    [1, 0, 0, 0.3],     # RGBA bán trong suốt
    'size':     [0.15, 0.15, 0.02], # 15×15×2 cm
},
```

---

## 7. Cấu hình mô hình CLIP

`color_sorting_vlm.py`:
```python
sim = VisionLanguagePandaSimulation(gui_mode=True, model_name="openai/clip-vit-base-patch32")
```
`patch32` nhanh, nhẹ (mặc định). Muốn chính xác hơn (chậm hơn) dùng
`openai/clip-vit-large-patch14`. Tự chọn GPU/CPU (`cuda` nếu có).

---

## 8. Kiểm thử nhanh (headless)

Xác minh partition + planner hoạt động mà không bật GUI:
```bash
../.venv/bin/python - <<'PY'
import sys; sys.path.insert(0, ".")
from panda_vision_simulation import VisionLanguagePandaSimulation
import pybullet as p
sim = VisionLanguagePandaSimulation(gui_mode=False)
sim.setup_simulation()
for _ in range(120): p.stepSimulation()
sim.set_initial_robot_pose()
assert sim.partition_id is not None and sim._path_planner is not None
sim.transfer_to([0.3,0.0,0.85], carry_object=None)   # né tường, tay rỗng
print("OK: partition + planner hoạt động")
sim.cleanup()
PY
```
Nếu thấy log `🧭 partition-aware path: N waypoints` nghĩa là né tường đã kích hoạt.

---

## 9. Lỗi thường gặp

| Triệu chứng | Nguyên nhân / cách xử lý |
|---|---|
| In `↪️ candidate #k would touch the wall; trying another path...` | bình thường — bộ lập kế hoạch **tự thử đường khác** (bay cao hơn / lách mép / margin rộng). |
| In `⚠️ no collision-free path found; using highest fly-over fallback` | **mọi** đường ứng viên đều quệt tường → tường quá cao so với tầm với Panda. **Giảm `height`** xuống ~0.08–0.15. |
| In `⚠️ arm touched the partition` khi chạy | đường fallback vẫn quệt (tường bất khả thi). Giảm `height` tường. |
| Robot với không tới điểm bay qua tường | tường quá cao so với tầm Panda → giảm `height`. |
| Lệnh quan hệ không nhận vật | màu/hình không khớp từ vựng (`red/blue/green/yellow` + `cube/sphere/cylinder`). |
| Stack lệch / vật tuột | hạn chế grasp sẵn có (xem `README.md`), không phải do motion planning. |
| Chạy chậm | giảm `camera_width/height`, hoặc tăng `max_step` / giảm `settle_steps`. |

---

## 10. Tài liệu liên quan
- `partition_planning.md` — thiết kế kiến trúc 4 tầng motion planning.
- `structure_data.md` — cấu trúc dữ liệu & luồng dữ liệu toàn dự án.
- `README.md` — tổng quan tính năng relational reasoning.
