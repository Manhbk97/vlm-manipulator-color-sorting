# Draft v2: Kiến trúc Planning 4 tầng cho Partition-Aware Manipulation

> Thay cho heuristic "bay cao hơn tường" ở `partition.cm` (v1), bản này dựng lại
> theo kiến trúc robotics chuẩn:
>
> **Task Planning → Path Planning → Trajectory Planning → Low-level Control**
>
> Mỗi tầng có đầu vào/đầu ra rõ ràng, có thể test riêng, và partition được xử lý
> đúng tầng của nó (path planning) thay vì nhét vào hàm di chuyển.

---

## 0. Vì sao tách 4 tầng (so với v1)

v1 trộn lẫn "quyết định đi đâu" với "đi như thế nào" trong `safe_move_to_position`.
Hệ quả: khó mở rộng (thêm tường thứ 2, vật cản động, ràng buộc gắp), khó test, và
mọi thao tác phải tự nhớ gọi đúng hàm an toàn.

Kiến trúc 4 tầng tách bạch:

| Tầng | Trả lời câu hỏi | Đầu vào | Đầu ra |
|---|---|---|---|
| **Task** | *Làm gì, theo thứ tự nào?* | lệnh ngôn ngữ / mục tiêu | danh sách subtask (pick A, place A@zone, …) |
| **Path** | *Đi qua những điểm nào để KHÔNG đụng?* | start/goal + vật cản (partition) | đường đi hình học (list waypoint, vô va chạm) |
| **Trajectory** | *Đi qua các điểm đó NHANH/MƯỢT ra sao?* | waypoint + giới hạn vận tốc/gia tốc | quỹ đạo theo thời gian q(t) (hoặc chuỗi setpoint) |
| **Low-level** | *Khớp nào nhận lệnh gì lúc này?* | setpoint q(t) | lệnh `setJointMotorControl2` mỗi bước sim |

Partition chỉ "sống" ở tầng **Path**. Ba tầng còn lại không cần biết tường tồn tại.

---

## 1. Task Planning (tầng cao nhất)

**Đã có sẵn phần lớn** — đây chính là `relational_reasoning.py` + `run_relational_command`.

- Đầu vào: `"stack all blue cubes, then put the red sphere on top"`.
- `CommandParser.parse()` → `list[Action]` (đã có).
- `ObjectSelector.resolve_targets()` → tên vật cụ thể (đã có).
- **Mới/làm rõ:** mỗi Action được khai triển thành chuỗi **motion subtask** dạng
  "đi từ điểm A tới điểm B" + thao tác gripper + **cập nhật trạng thái gắn vật**.

  Mượn đúng thứ tự stage của MTC, `pick(red_cube)` →
  `[move approach (tay rỗng), move grasp, close gripper, ATTACH(red_cube),
    move lift (đã gắn vật)]`.
  Và `place(...)` → `[move pre-place (đã gắn vật), move lower, open gripper,
    DETACH, move retreat (tay rỗng)]`.

  Mấu chốt: **trước ATTACH** các chặng di chuyển dùng `attached=None`; **sau
  ATTACH** (lift, mang đi, hạ xuống) dùng `attached=<red_cube>` để né tường theo
  cả vật. Điều này tương ứng `ModifyPlanningScene: attach/detach object` trong MTC.

> Cấu trúc dữ liệu đề xuất: `MotionRequest(goal_xyz, constraints, attached)` —
> tầng dưới chỉ nhận cái này, không quan tâm nó sinh từ "pick" hay "place".
>
> **Mượn từ MTC (quan trọng nhất):** thay vì cờ `is_transport: bool` mơ hồ, ta
> mang theo **vật đã gắn vào tay** (`attached`). Khi cầm vật, vật trở thành "một
> phần của robot", nên tầng Path phải né tường theo **kích thước tổng = end-effector
> + vật**, không chỉ điểm end-effector. Đây chính là cơ chế *attach object* của
> MTC `ModifyPlanningScene`.

```python
@dataclass
class AttachedObject:
    name: str                # tên vật đang cầm (vd 'red_cube')
    half_extents: tuple      # nửa kích thước (hx, hy, hz) lấy từ AABB lúc gắp
    grasp_offset: tuple      # lệch tâm vật so với điểm end-effector (dx,dy,dz)

@dataclass
class MotionRequest:
    goal_xyz: tuple                       # đích end-effector
    keep_orientation: bool = True         # giữ tool thẳng đứng (gắp/thả) hay tự do
    attached: Optional[AttachedObject] = None  # vật đang gắn vào tay (None = tay rỗng)
```

> `attached=None` ⇒ né tường chỉ theo end-effector (như v1). `attached=<vật>` ⇒
> né tường theo cả khối vật đang mang. Mọi tầng dưới đọc `attached` để biết
> "khối va chạm" thực sự là gì.

---

## 2. Path Planning (tầng XỬ LÝ PARTITION)

Trả lời: *từ start tới goal, đi qua những waypoint nào để không đụng tường?*

### 2.1 Mô hình vật cản
- Lấy AABB tường: `p.getAABB(self.partition_id)` → hộp `(xmin..xmax, ymin..ymax, top_z)`.
- Nới `margin` ngang + coi đây là vùng cấm cho **đường đi ngang ở thấp**.

### 2.1b "Khối va chạm" của robot phụ thuộc `attached` (mượn từ MTC) ⭐

Đây là điểm quan trọng nhất mà ta học từ MTC. Path planning **không** chỉ né cho
một điểm (end-effector), mà cho **khối vật lý mà robot đang chiếm chỗ**:

- `attached is None` (tay rỗng): khối ≈ end-effector → coi như một điểm/quả cầu
  bán kính nhỏ `r_ee`.
- `attached = <vật>` (đang mang): khối = end-effector **+ vật**. Vật thò ra ngoài
  tay theo `half_extents` + `grasp_offset`. → Phải **nới rộng vùng cấm của tường**
  thêm đúng phần thò ra đó (Minkowski-style inflation), VÀ **nâng clearance dọc**
  để **đáy vật** (không phải đáy tool) vượt khỏi đỉnh tường.

Hàm dẫn xuất:
```
carry_radius(attached)  = r_ee + max(hx, hy)            # bán kính chiếm chỗ ngang
carry_bottom_drop(attached) = hz + |grasp_offset.z|     # vật thò xuống dưới điểm EE bao nhiêu
```
- Vùng cấm ngang của tường được **inflate thêm `carry_radius`**: vật to ⇒ phải
  tránh xa tường hơn.
- Độ cao bay qua tường tính theo **đáy vật**:
  `z_over_ee = top_z + clearance + carry_bottom_drop`
  (để chính cạnh dưới của vật, chứ không phải đầu tool, cao hơn đỉnh tường).

### 2.2 Thuật toán (chọn theo độ phức tạp mong muốn)

**Phương án A — Waypoint trên cao (đơn giản, đủ cho 1 tường thẳng):**
```
inflate = carry_radius(req.attached)                 # 0 nếu tay rỗng
wall = _partition_aabb() nới thêm (margin + inflate)  # vùng cấm phụ thuộc vật mang

nếu segment(start_xy, goal_xy) KHÔNG cắt `wall`:
    path = [start, goal]
ngược lại:
    z_over = top_z + clearance + carry_bottom_drop(req.attached)  # đáy VẬT vượt tường
    path = [ start,
             (start_xy, z_over),        # nâng tại chỗ (đủ cao cho cả vật)
             (goal_xy,  z_over),        # bay ngang trên đỉnh tường
             goal ]                     # hạ xuống
```
→ Khác v1 ở 2 chỗ: (1) **vùng cấm nở theo kích thước vật**, (2) **độ cao bay tính
theo đáy vật**, không phải đầu tool. Tay rỗng ⇒ thoái biến đúng về v1.

**Phương án B — Đi vòng qua đầu tường (nếu muốn giữ tay thấp):**
- Nếu goal nằm trong dải y của tường, chèn waypoint ngang qua **mép tường**
  (`y = ymax + margin` hoặc `ymin - margin`) rồi mới sang phía kia. Cho quỹ đạo
  "lách qua khe" thay vì bay lên.

**Phương án C — Grid/RRT 2D (tổng quát, để dành):**
- Rời rạc hoá mặt bàn thành lưới, đánh dấu ô tường là cấm, chạy A* trên (x,y).
- Hoặc RRT trong không gian (x,y,z). Cần khi có **nhiều tường / tường chữ L / vật
  cản động**. KHÔNG cần cho bản đầu — nhưng kiến trúc đã chừa chỗ: chỉ thay ruột
  hàm `plan_path`, các tầng khác không đổi.

### 2.3 Hàm đề xuất
| Hàm | Vào → Ra |
|---|---|
| `_partition_aabb()` | — → `(xmin,xmax,ymin,ymax,top_z)` (cache) |
| `carry_radius(attached)` | `AttachedObject?` → float (0 nếu None) |
| `carry_bottom_drop(attached)` | `AttachedObject?` → float (0 nếu None) |
| `segment_hits_partition(a_xy, b_xy, inflate=0)` | 2 điểm + nới → bool |
| `plan_path(req: MotionRequest)` | request (gồm `attached`) → `list[waypoint_xyz]` (vô va chạm) |
| `validate_path(path, attached)` | path + vật → bool (mọi waypoint, **tính cả khối vật**, nằm ngoài vùng cấm) |

> `attached` được "bơm" vào `MotionRequest` ở tầng Task ngay sau bước ATTACH
> (mục 1) và gỡ ra sau DETACH. Tầng Path chỉ việc đọc nó.

---

## 3. Trajectory Planning

Trả lời: *đi qua các waypoint đó mượt và đúng động học ra sao?*

- Đầu vào: `list[waypoint_xyz]` từ tầng Path.
- IK từng waypoint → cấu hình khớp `q_i` (giữ `move_to_position` IK hiện có làm
  tiện ích).
- Nội suy giữa các `q_i` để có chuyển động mượt:
  - **Tối thiểu:** tuyến tính theo khớp + giới hạn `maxVelocity` (đã có trong code).
  - **Tốt hơn:** time-parameterize bằng **trapezoidal velocity profile** hoặc
    **cubic/quintic spline** trên từng đoạn, tôn trọng `v_max`, `a_max`.
- Đầu ra: chuỗi setpoint `q(t)` (hoặc list `q` dày + thời gian mỗi bước).

| Hàm | Vào → Ra |
|---|---|
| `ik_for_waypoints(path)` | list xyz → list `q` |
| `time_parameterize(q_list, v_max, a_max)` | list `q` → list `(q, dt)` setpoints |

> Lưu ý gắp/thả: với `keep_orientation=True`, truyền orientation thẳng đứng vào IK
> cho mọi waypoint (giữ tool ổn định khi mang vật).

---

## 4. Low-level Control (tầng thấp nhất)

Trả lời: *gửi lệnh gì xuống từng khớp mỗi bước vật lý?*

- **Đã có:** `setJointMotorControl2(..., POSITION_CONTROL, force, maxVelocity)` +
  vòng `stepSimulation()` trong `wait_for_movement` / `control_gripper`.
- **Mới:** một bộ thực thi nuốt chuỗi setpoint từ tầng Trajectory:
```
execute_trajectory(setpoints):
    for (q, dt) in setpoints:
        for j in range(7): setJointMotorControl2(robot, j, POSITION_CONTROL, q[j], force, maxVelocity)
        bước sim trong dt giây
    (tuỳ chọn) cảnh báo sớm nếu có va chạm với tường:
        getContactPoints(robot, partition) == []                    # tay/cánh tay
        và nếu đang mang vật: getContactPoints(attached_id, partition) == []  # cả VẬT
```
- Gripper vẫn dùng `control_gripper` như cũ (đây là "task subtask", không phải
  motion liên tục).

| Hàm | Vào → Ra |
|---|---|
| `execute_trajectory(setpoints)` | list `(q,dt)` → — (drive khớp) |

---

## 5. Luồng tổng (đường đi của một lệnh)

```
"stack all blue cubes, then put the red sphere on top"
        │  TASK: relational_reasoning
        ▼
list[Action] → khai triển → list[MotionRequest] + gripper + ATTACH/DETACH
        │                       (sau ATTACH: req.attached = <vật đang cầm>)
        │  PATH: plan_path(req)  ── biết partition ──> _partition_aabb()
        │        né tường theo KHỐI = end-effector + req.attached  ⭐
        ▼
list[waypoint_xyz]  (đã né tường)
        │  TRAJECTORY: ik_for_waypoints → time_parameterize
        ▼
list[(q, dt)] setpoints (mượt, đúng v/a-max)
        │  LOW-LEVEL: execute_trajectory
        ▼
setJointMotorControl2 + stepSimulation  →  PyBullet physics
```

Một hàm tiện ích gói toàn bộ Path→Trajectory→Control cho 1 chặng:
`move_planned(goal_xyz, ...)` — sẽ là hàm thay thế cho các lời gọi
`move_to_position` / `safe_move_to_position` ở chặng ngang.

---

## 6. So sánh v1 (heuristic) vs v2 (4 tầng)

| Tiêu chí | v1 — "bay cao hơn tường" | v2 — Task→Path→Trajectory→Control |
|---|---|---|
| **Partition xử lý ở đâu** | nhét trong `safe_move_to_position` (lẫn lộn) | đúng 1 tầng: Path |
| **Tách bạch trách nhiệm** | thấp — di chuyển + né + IK chung 1 chỗ | cao — mỗi tầng 1 việc, test riêng được |
| **Mở rộng (tường 2, chữ L, vật cản động)** | phải viết lại logic né | chỉ thay ruột `plan_path` (A*/RRT), tầng khác giữ nguyên |
| **Chất lượng chuyển động** | giật cục theo waypoint, không kiểm soát v/a | có time-parameterization, mượt, tôn trọng v_max/a_max |
| **Khả năng test** | khó cô lập (phải chạy cả pick) | `segment_hits_partition`, `plan_path`, `validate_path` test thuần hình học |
| **Khớp lý thuyết robotics** | ad-hoc | chuẩn sách giáo khoa (motion planning stack) |
| **Công sức triển khai** | thấp (sửa 1 hàm) | trung bình–cao (thêm 4–6 hàm + refactor mover) |
| **Rủi ro vỡ hành vi cũ** | thấp | trung bình (cần test hồi quy kỹ) |
| **Bảo trì lâu dài** | nợ kỹ thuật tăng dần | sạch, đáng đầu tư nếu còn phát triển tiếp |

**Kết luận đề xuất:** dùng **v2** làm khung kiến trúc, nhưng triển khai tăng dần:
- Bước 1: dựng đủ 4 tầng với `plan_path` = **Phương án A** (waypoint trên cao).
  → Bằng đúng hành vi v1 nhưng đã đúng kiến trúc.
- Bước 2: nâng Trajectory lên trapezoidal/spline cho mượt.
- Bước 3: khi cần, thay `plan_path` bằng A*/RRT — không động tới 3 tầng kia.

Như vậy lấy được sự sạch sẽ của v2 mà không phải làm path-planning phức tạp ngay.

---

## 7. Phân rã file / hàm đề xuất (gợi ý)

- Có thể gom 4 tầng vào module mới `motion_planning.py` (giữ
  `panda_vision_simulation.py` gọn), expose:
  `MotionRequest`, `plan_path`, `ik_for_waypoints`, `time_parameterize`,
  `execute_trajectory`, và facade `move_planned(sim, goal, ...)`.
- `panda_vision_simulation` chỉ giữ tham chiếu hình học (robot_id, partition_id)
  và gọi facade.

---

## 8. Kiểm thử theo tầng

| Tầng | Test |
|---|---|
| Task | parse + khai triển ra đúng chuỗi MotionRequest; **ATTACH bơm đúng `attached`, DETACH gỡ ra** |
| Path (tay rỗng) | `segment_hits_partition` đúng các ca biên; cùng phía → path 2 điểm |
| Path (mang vật) ⭐ | với `attached`, vùng cấm **nở theo `carry_radius`** và độ cao bay **tính theo đáy vật**; vật to phải tránh xa tường hơn vật nhỏ; `validate_path` kiểm cả khối vật |
| Trajectory | setpoint liên tục (không nhảy khớp > ngưỡng); tôn trọng v_max |
| Low-level | chạy thật 1 chặng băng tường KHI ĐANG MANG VẬT: `getContactPoints(robot, partition)` **và** `getContactPoints(attached_id, partition)` đều rỗng xuyên suốt |
| Hồi quy | lệnh relational cũ vẫn hoàn tất; stack vẫn dựng đúng |

---

## 9. Checklist triển khai (bước 1 — ✅ ĐÃ XONG, file `motion_planning.py`)

- [x] `MotionRequest` + `AttachedObject` dataclass. → `motion_planning.py`
- [x] Bước Task: ATTACH (`make_attached_object` đọc `half_extents` từ AABB + `grasp_offset` lúc gắp). `transfer_to(carry_object=...)` bơm `attached` đúng lúc; DETACH = gọi lại với `carry_object=None`. Đồng bộ `self.held_object`.
- [x] `_partition_aabb()` + `carry_radius()` + `carry_bottom_drop()`.
- [x] `segment_hits_partition(a, b, inflate)` (nới theo vật).
- [x] `plan_path()` = Phương án A — **vùng cấm nở theo `carry_radius`, độ cao theo `carry_bottom_drop`**.
- [x] `ik_for_waypoints()` (tái dùng IK link 11 hiện có).
- [x] `time_parameterize()` tối thiểu (chia nhỏ bước khớp ≤ `max_step`).
- [x] `execute_trajectory()` (check contact cho cả robot **và** vật mang với tường).
- [x] facade `move_planned()` + `sim.transfer_to()`; đã thay chặng ngang trong `pick_object` (tiếp cận), `place_object_on_top` (mang vật về tower), `place_object_in_sorting_zone` (mang vật tới zone).
- [x] Test headless: Path tay rỗng (2 vs 4 waypoint) + Path mang vật (vùng cấm nở, đáy vật vượt tường) + carry thật (EE+vật vượt đỉnh tường) + hồi quy lệnh relational — **tất cả PASS**.

## 9b. Bước 2 — ✅ ĐÃ XONG: Replan nhiều ứng viên + kiểm tra-trước (pre-flight)

Khi một đường đi có thể khiến **cánh tay** (không chỉ đầu kẹp) quệt tường, hệ
thống giờ **tự thử đường khác** thay vì chỉ cảnh báo. Triển khai trong
`motion_planning.py`:

- **`plan_path_candidates(req, start)`** — sinh **danh sách** đường ứng viên xếp
  theo thứ tự rẻ→né mạnh: (0) đi thẳng nếu không cắt tường, (1) bay qua đỉnh,
  (2) bay cao hơn, (3-4) lách qua mép tường, (5) bay rất cao. (`plan_path` cũ
  vẫn còn, trả ứng viên đầu — tương thích ngược.)
- **`simulate_path_collision(sim, setpoints, attached)`** — **mô phỏng thử,
  KHÔNG thực thi**: lưu trạng thái khớp (và pose vật), `resetJointState` theo
  từng setpoint, `getClosestPoints` **toàn cánh tay** (và vật) với tường, rồi
  **khôi phục nguyên trạng**. Robot không bao giờ thực sự đâm tường khi đang dò.
- **`move_planned`** — duyệt ứng viên, mô phỏng từng cái, **chọn cái sạch đầu
  tiên** rồi mới thực thi. Nếu không cái nào sạch → fallback bay-cao-nhất kèm
  cảnh báo (không crash).

Đây chính là cơ chế *plan → check → replan* (mượn tinh thần "nhiều Solutions"
của MTC), và phần kiểm-tra-toàn-thân là bản giản lược của collision-check trong
PlanningScene.

### Giới hạn còn lại
- Với tường **rất cao** (vd `height=0.4-0.5`), khuỷu Panda (link 4) **không thể**
  vươn qua → *mọi* ứng viên đều quệt; replan sẽ báo "no collision-free path" và
  fallback. Đây là **giới hạn vật lý/tầm với**, không phải lỗi thuật toán. Cách
  xử lý: **đặt `height` ~0.08–0.15** (đã kiểm chứng fly-over sạch ở các mức này).
- Lách-mép hiện chỉ chèn waypoint ngoài span tường; với tường dài/đặt sát biên
  workspace nó có thể không khả thi. Tổng quát hơn → **Phương án C (RRT C-space)**:
  chỉ cần thay ruột `plan_path_candidates`, ba tầng kia giữ nguyên.

---

# 10. Review & Đánh giá: đối chiếu với MoveIt Task Constructor (MTC)

> Tham khảo: framework pick-and-place chuẩn của ROS — *MoveIt Task Constructor*.
> Dưới đây đối chiếu outline 4 tầng ở trên với cách MTC tổ chức bài toán, chỉ ra
> chỗ ta **đã đúng hướng**, chỗ MTC **làm tốt hơn**, và điều nên mượn.

## 10.1 MTC tổ chức thế nào (tóm tắt)

MTC phân rã một bài toán phức tạp thành cây **Task → Stages**. Mỗi Stage là một
bài con; chúng nối với nhau qua **InterfaceState** (trạng thái biên) và sinh ra
**Solutions**. Có 3 loại stage theo cách lan truyền lời giải:

- **Generator** — tự sinh kết quả độc lập, lan **cả hai phía** (vd: sinh nhiều
  *grasp pose*, lấy *current state*).
- **Propagator** — nhận trạng thái từ một phía, giải bài con, đẩy sang phía kia
  (vd: *approach/retreat* dạng Cartesian, *lift*).
- **Connector** — không tự sinh, mà **nối hai trạng thái biên** của hai hàng xóm
  độc lập (vd: *Connect* từ current-state tới pre-grasp).

Tổ chức bằng **Container**: *Serial* (chỉ nhận lời giải đầu-cuối liền mạch),
*Parallel* (nhiều phương án thay thế), *Wrapper* (bọc 1 stage để lọc/biến đổi,
vd `ComputeIK` bọc generator pose).

Chuỗi stage pick-and-place điển hình của MTC:
`CurrentState → Open Hand → Connect → Approach → GenerateGraspPose+ComputeIK →
AllowCollision(hand,object) → Close Hand → AttachObject → Lift → Connect →
GeneratePlacePose+ComputeIK → Lower → Open Hand → DetachObject →
ForbidCollision → Retreat`.

**Điểm cốt lõi:** MTC tách *cấu trúc nhiệm vụ* khỏi *bộ giải chuyển động*. Solver
là backend cắm-rút: **PipelinePlanner (OMPL)**, **JointInterpolationPlanner**,
**CartesianPath** — mỗi chặng chọn solver phù hợp.

## 10.2 Outline của ta ÁNH XẠ sang MTC ra sao

| Khái niệm MTC | Tương ứng trong outline v2 | Nhận xét |
|---|---|---|
| Task | `run_relational_command` (chuỗi Action) | ✅ có |
| Stage (đơn vị bài con) | mỗi `MotionRequest` / subtask | ✅ tương đương sơ khai |
| Solver cắm-rút (OMPL/Cartesian/JointInterp) | `plan_path` Phương án A/B/C đổi được | ✅ đúng tinh thần, nhưng chưa thành "interface" |
| Generator (grasp pose) | **THIẾU** — ta hard-code 1 approach thẳng đứng | ⚠️ điểm yếu chính |
| Propagator (approach/lift Cartesian) | các chặng `move_to_position` dọc trục z | 🟡 có hành vi, chưa thành stage |
| Connector (nối 2 trạng thái) | chặng ngang `move_planned` | 🟡 gần giống |
| ModifyPlanningScene (allow/forbid collision, attach/detach) | **ĐÃ TÍCH HỢP** (mục 1 + 2.1b): ATTACH/DETACH + `attached` trong MotionRequest | ✅ Path né tường theo cả khối vật mang |
| InterfaceState + Solutions (nhiều lời giải, chọn tối ưu) | **THIẾU** — ta chạy 1 lời giải, fail thì dừng | ⚠️ không có backtracking |
| Container Serial/Parallel | chỉ tuần tự | 🟡 đủ cho bài này |

## 10.3 MTC làm tốt hơn ta ở đâu (điểm nên học)

1. **Grasp/Place là GENERATOR, không hard-code.** MTC sinh **nhiều** grasp pose
   (xoay quanh trục, `angle_delta`) rồi để IK + planner lọc cái khả thi. Ta đang
   cố định "tiếp cận từ trên xuống" → dễ fail khi tường/vật chắn hướng đó. → Nên
   thêm một bước *sinh nhiều phương án tiếp cận* và chọn cái path-planning giải được.

2. **Quản lý collision tường minh (ModifyPlanningScene). ✅ ĐÃ ÁP DỤNG.** MTC
   *attach* vật vào tay để planner coi vật là một phần robot khi né tường. → Đã
   tích hợp vào outline: bước **ATTACH/DETACH** ở tầng Task (mục 1) bơm
   `attached` vào `MotionRequest`, và tầng Path (mục 2.1b) **nở vùng cấm theo
   `carry_radius` + nâng độ cao theo `carry_bottom_drop`** — nên khi mang vật,
   **chính cái vật** cũng né tường, không chỉ end-effector. Đây là điểm cốt lõi
   của bài partition và đã được hiện thực hoá trong thiết kế.

3. **Nhiều lời giải + chọn tối ưu (Solutions/cost).** MTC giữ nhiều giải pháp,
   xếp theo cost, cho phép backtracking khi một nhánh bế tắc. Ta "1 phát ăn ngay,
   fail thì dừng". → Chưa cần ngay, nhưng kiến trúc nên chừa chỗ cho `plan_path`
   trả về **danh sách** path xếp hạng thay vì 1 path.

4. **Solver là interface chuẩn hoá.** Ta nói "đổi ruột `plan_path`" — MTC chính
   thức hoá điều đó thành *planner interface*. → Nên định nghĩa
   `PathPlanner.plan(req) -> list[path]` như một protocol để A* / RRT / waypoint
   cắm vào cùng chỗ.

## 10.4 Ta ĐÚNG hướng ở đâu (không cần đổi)

- **Tách 4 tầng** trùng tinh thần MTC: *task structure* tách khỏi *motion solver*.
- **Triển khai tăng dần** (A → trajectory mượt → RRT) hợp lý: MTC cũng cho bắt đầu
  bằng `JointInterpolationPlanner` rồi nâng lên OMPL/Cartesian.
- **Partition đặt ở tầng Path** là đúng — trong MTC, vật cản nằm trong
  *PlanningScene* mà solver tham chiếu, không nhét vào task logic.
- Với bài toán nhỏ (1 robot, 1 tường thẳng, scene tĩnh), **không cần** toàn bộ bộ
  máy InterfaceState/Parallel của MTC — over-engineering.

## 10.5 Đánh giá tổng thể

| Tiêu chí | Điểm | Ghi chú |
|---|---|---|
| Phân tầng trách nhiệm | 8/10 | đúng trục Task/Path/Trajectory/Control như MTC |
| Xử lý partition đúng chỗ | 9/10 | đặt ở Path = chuẩn |
| Grasp/place pose | 4/10 | hard-code, chưa "generator" như MTC (còn để dành) |
| Quản lý collision/attach vật | **8/10** | ✅ đã tích hợp attach + né tường theo khối vật (mục 1, 2.1b) |
| Nhiều lời giải / backtracking | 3/10 | chạy 1 path; nên chừa chỗ trả list (còn để dành) |
| Solver interface hoá | 6/10 | đổi được nhưng chưa thành protocol chuẩn |
| Phù hợp quy mô bài toán | 9/10 | không sa đà bộ máy nặng của MTC |

**Kết luận:** Outline đã **đúng kiến trúc lớn** theo đúng tinh thần MTC (tách
task ↔ motion, partition ở Path, solver thay được).

- **(c) ✅ ĐÃ TÍCH HỢP — ưu tiên số 1, đã làm.** Mô hình **attach vật khi mang**
  để Path né tường theo kích thước *vật*, không chỉ end-effector. Đây là điểm
  MTC làm bài bản nhất và hợp bài partition nhất → đã đưa vào mục 1 (ATTACH/DETACH),
  2.1b (carry geometry), và checklist.

Hai điều còn **để dành** (làm sau, kiến trúc đã chừa chỗ):

- **(a)** Cho `plan_path` trả **danh sách** path xếp hạng (mở đường backtracking),
  chuẩn hoá thành `PathPlanner.plan(req) -> list[path]`.
- **(b)** Sinh **nhiều phương án tiếp cận/đặt** (generator) thay vì cố định trên-xuống.

Những thứ **không nên** bê nguyên từ MTC vào bài này: InterfaceState 2 chiều,
Parallel container, cost-ranking phức tạp — thừa so với scene 1 tường tĩnh.

## 10.6 Nguồn tham khảo

- MoveIt Task Constructor — Pick and Place (Rolling):
  https://moveit.picknik.ai/main/doc/tutorials/pick_and_place_with_moveit_task_constructor/pick_and_place_with_moveit_task_constructor.html
- MTC docs — Pick and Place:
  https://moveit.github.io/moveit_task_constructor/tutorials/pick-and-place.html
- MoveIt Pro — Pick and Place using MTC:
  https://docs.picknik.ai/6/how_to/pick_and_place_using_mtc/
