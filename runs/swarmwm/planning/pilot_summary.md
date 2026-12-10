# Pilot lập kế hoạch nhiều bước

Scene train: scene_0000, scene_0250, scene_0500, scene_0750

Bộ lập lịch tập trung có toàn bộ trạng thái causal hiện tại. Mỗi frame có thể gửi tối đa 96 bit.
Số bit thực gửi khác nhau khi có SKIP. Các số dưới đây so cùng cap và chỉ dùng chẩn đoán.

| Arm | AP | G4 ở precision chung | Bit tổng | ΔAP so H1 | Tỷ lệ hành động khác H1 |
|---|---:|---:|---:|---:|---:|
| O-OBJT | 0.157839 | 0.1780 | 0 | +0.000000 | 0.000 |
| cv-H1 | 0.158407 | 0.2094 | 6624 | +0.000000 | 0.000 |
| cv-H3 | 0.158168 | 0.1937 | 6624 | -0.000239 | 0.188 |
| cv-H5 | 0.158168 | 0.1937 | 6624 | -0.000239 | 0.188 |
| cv-H10 | 0.158168 | 0.1937 | 6624 | -0.000239 | 0.188 |
| objt-H1 | 0.158062 | 0.1990 | 6624 | +0.000000 | 0.000 |
| objt-H3 | 0.157939 | 0.1937 | 6528 | -0.000123 | 0.150 |
| objt-H5 | 0.157939 | 0.1937 | 6528 | -0.000123 | 0.150 |
| objt-H10 | 0.157939 | 0.1937 | 6528 | -0.000123 | 0.150 |
| future_obs-H1 | 0.158314 | 0.2304 | 6624 | +0.000000 | 0.000 |
| future_obs-H3 | 0.158279 | 0.2304 | 6528 | -0.000035 | 0.100 |
| future_obs-H5 | 0.158283 | 0.2304 | 6528 | -0.000030 | 0.113 |
| future_obs-H10 | 0.158283 | 0.2304 | 6528 | -0.000030 | 0.113 |
| future_both-H1 | 0.157895 | 0.1885 | 3936 | +0.000000 | 0.000 |
| future_both-H3 | 0.157942 | 0.1885 | 3936 | +0.000048 | 0.138 |
| future_both-H5 | 0.157942 | 0.1885 | 3936 | +0.000048 | 0.138 |
| future_both-H10 | 0.157942 | 0.1885 | 3936 | +0.000048 | 0.138 |

Giới hạn gồm bốn scene train đã dùng OBJ-T, một channel seed theo scene, beam width 2,
shortlist 4 và risk proxy được định nghĩa trước pilot. Số liệu chưa chấm tracking identity.
Phép so CV/OBJ-T dùng cùng nội dung message thực thi OBJ-T và receiver OBJ-T.
Chi tiết latency và horizon theo giây được lưu trong JSON summary.

## Từng scene

| Scene | Arm | AP | ΔAP so H1 | G4 ở precision chung |
|---|---|---:|---:|---:|
| scene_0000 | O-OBJT | 0.176055 | +0.000000 | 0.1087 |
| scene_0000 | cv-H1 | 0.176312 | +0.000000 | 0.1087 |
| scene_0000 | cv-H3 | 0.176375 | +0.000062 | 0.1087 |
| scene_0000 | cv-H5 | 0.176375 | +0.000062 | 0.1087 |
| scene_0000 | cv-H10 | 0.176375 | +0.000062 | 0.1087 |
| scene_0000 | objt-H1 | 0.175980 | +0.000000 | 0.1087 |
| scene_0000 | objt-H3 | 0.175980 | +0.000000 | 0.1087 |
| scene_0000 | objt-H5 | 0.175980 | +0.000000 | 0.1087 |
| scene_0000 | objt-H10 | 0.175980 | +0.000000 | 0.1087 |
| scene_0000 | future_obs-H1 | 0.176206 | +0.000000 | 0.1087 |
| scene_0000 | future_obs-H3 | 0.176139 | -0.000067 | 0.1087 |
| scene_0000 | future_obs-H5 | 0.176139 | -0.000067 | 0.1087 |
| scene_0000 | future_obs-H10 | 0.176139 | -0.000067 | 0.1087 |
| scene_0000 | future_both-H1 | 0.175988 | +0.000000 | 0.1087 |
| scene_0000 | future_both-H3 | 0.176117 | +0.000129 | 0.1087 |
| scene_0000 | future_both-H5 | 0.176117 | +0.000129 | 0.1087 |
| scene_0000 | future_both-H10 | 0.176117 | +0.000129 | 0.1087 |
| scene_0250 | O-OBJT | 0.066324 | +0.000000 | 0.0000 |
| scene_0250 | cv-H1 | 0.066338 | +0.000000 | 0.0000 |
| scene_0250 | cv-H3 | 0.066332 | -0.000007 | 0.0000 |
| scene_0250 | cv-H5 | 0.066332 | -0.000007 | 0.0000 |
| scene_0250 | cv-H10 | 0.066332 | -0.000007 | 0.0000 |
| scene_0250 | objt-H1 | 0.066316 | +0.000000 | 0.0000 |
| scene_0250 | objt-H3 | 0.066316 | +0.000000 | 0.0000 |
| scene_0250 | objt-H5 | 0.066316 | +0.000000 | 0.0000 |
| scene_0250 | objt-H10 | 0.066316 | +0.000000 | 0.0000 |
| scene_0250 | future_obs-H1 | 0.066321 | +0.000000 | 0.0000 |
| scene_0250 | future_obs-H3 | 0.066321 | +0.000000 | 0.0000 |
| scene_0250 | future_obs-H5 | 0.066321 | +0.000000 | 0.0000 |
| scene_0250 | future_obs-H10 | 0.066321 | +0.000000 | 0.0000 |
| scene_0250 | future_both-H1 | 0.066330 | +0.000000 | 0.0000 |
| scene_0250 | future_both-H3 | 0.066317 | -0.000013 | 0.0000 |
| scene_0250 | future_both-H5 | 0.066317 | -0.000013 | 0.0000 |
| scene_0250 | future_both-H10 | 0.066317 | -0.000013 | 0.0000 |
| scene_0500 | O-OBJT | 0.155005 | +0.000000 | 0.0968 |
| scene_0500 | cv-H1 | 0.155897 | +0.000000 | 0.1290 |
| scene_0500 | cv-H3 | 0.155573 | -0.000325 | 0.0968 |
| scene_0500 | cv-H5 | 0.155573 | -0.000325 | 0.0968 |
| scene_0500 | cv-H10 | 0.155573 | -0.000325 | 0.0968 |
| scene_0500 | objt-H1 | 0.153903 | +0.000000 | 0.0968 |
| scene_0500 | objt-H3 | 0.154410 | +0.000507 | 0.1290 |
| scene_0500 | objt-H5 | 0.154410 | +0.000507 | 0.1290 |
| scene_0500 | objt-H10 | 0.154410 | +0.000507 | 0.1290 |
| scene_0500 | future_obs-H1 | 0.154308 | +0.000000 | 0.1935 |
| scene_0500 | future_obs-H3 | 0.154308 | +0.000000 | 0.1935 |
| scene_0500 | future_obs-H5 | 0.154300 | -0.000008 | 0.1935 |
| scene_0500 | future_obs-H10 | 0.154300 | -0.000008 | 0.1935 |
| scene_0500 | future_both-H1 | 0.153266 | +0.000000 | 0.0968 |
| scene_0500 | future_both-H3 | 0.153266 | +0.000000 | 0.0968 |
| scene_0500 | future_both-H5 | 0.153266 | +0.000000 | 0.0968 |
| scene_0500 | future_both-H10 | 0.153266 | +0.000000 | 0.0968 |
| scene_0750 | O-OBJT | 0.293240 | +0.000000 | 0.2018 |
| scene_0750 | cv-H1 | 0.294824 | +0.000000 | 0.2018 |
| scene_0750 | cv-H3 | 0.294267 | -0.000557 | 0.2018 |
| scene_0750 | cv-H5 | 0.294267 | -0.000557 | 0.2018 |
| scene_0750 | cv-H10 | 0.294267 | -0.000557 | 0.2018 |
| scene_0750 | objt-H1 | 0.294307 | +0.000000 | 0.2193 |
| scene_0750 | objt-H3 | 0.293505 | -0.000803 | 0.2193 |
| scene_0750 | objt-H5 | 0.293505 | -0.000803 | 0.2193 |
| scene_0750 | objt-H10 | 0.293505 | -0.000803 | 0.2193 |
| scene_0750 | future_obs-H1 | 0.295041 | +0.000000 | 0.2193 |
| scene_0750 | future_obs-H3 | 0.294809 | -0.000232 | 0.2193 |
| scene_0750 | future_obs-H5 | 0.294809 | -0.000232 | 0.2193 |
| scene_0750 | future_obs-H10 | 0.294809 | -0.000232 | 0.2193 |
| scene_0750 | future_both-H1 | 0.293920 | +0.000000 | 0.2018 |
| scene_0750 | future_both-H3 | 0.293829 | -0.000091 | 0.2018 |
| scene_0750 | future_both-H5 | 0.293829 | -0.000091 | 0.2018 |
| scene_0750 | future_both-H10 | 0.293829 | -0.000091 | 0.2018 |

## Diễn giải phạm vi pilot

Horizon dài có thể thay đổi hành động trong receiver có state tồn tại qua nhiều frame.
Hiệu quả task còn phụ thuộc risk proxy, độ rộng beam, shortlist và mô hình dự đoán.
Nếu tham chiếu có thông tin tương lai kém greedy causal, kết quả chỉ phản ánh lời giải tìm được
với proxy này. Cần chẩn đoán search/proxy trước khi dùng chênh lệch đó làm headroom.
CV và OBJ-T ở đây chỉ thay forecast bên trong planner. Nội dung gói và receiver đều dùng OBJ-T.
Validation tiếp theo cần baseline Q3 dưới cùng uplink, đối chứng trạng thái receiver và đường
Pareto theo actual bytes. Bằng chứng từ pilot này chưa đủ để quyết định về learned imagination.
