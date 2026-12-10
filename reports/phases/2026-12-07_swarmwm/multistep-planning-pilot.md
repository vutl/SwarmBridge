# Pilot horizon cho trạng thái thông tin bên nhận

Khóa thiết kế ngày 11/12/2026 trước khi đọc kết quả pilot. Mục tiêu là kiểm tra chuỗi hành động gửi có giá trị
tích lũy qua nhiều frame hay không. Đây là bước chẩn đoán trên dữ liệu train để chuẩn bị phép thử đầy đủ.

## Thông tin, dữ liệu và đầu vào

- Dùng lại Coverage2, OBJ-T đã train, codec bit thực và fusion association + covariance intersection.
- Bên nhận là UAV0, bốn UAV còn lại cung cấp candidate. Bộ lập lịch tập trung được xem toàn bộ local tracks
  hiện tại và bảng message bên nhận. Truy cập này là giả định thông tin mạnh, cần tính chi phí nếu triển khai.
- Smoke dùng một scene train. Pilot dùng bốn scene train theo thứ tự sorted rồi stride 35. Ghi tên scene trong
  artifact. Các scene này đã dùng train OBJ-T. Val và test dành cho bước sau khi chốt thiết kế.
- GT chỉ dùng chấm điểm. Planner causal dùng snapshot đến frame hiện tại, OBJ-T/CV và phân bố trễ đã biết.
  Timestamps tương lai được ước lượng từ trung vị khoảng cách frame đã quan sát, mặc định 0,5 s ở frame đầu.

## Phép so

Các horizon 1, 3, 5, 10 frame dùng chung beam width 2, shortlist tối đa 4 update và hành động SKIP.
Mỗi bước thực thi tối đa một update trên toàn uplink. Sau mỗi frame, planner chạy lại từ trạng thái thật.
Mọi horizon có thêm hai frame đánh giá sau quyết định cuối, không gửi mới trong phần đuôi. H1 vì thế vẫn tính
giá trị của gói đến trễ 1–2 frame. Horizon danh nghĩa đếm số quyết định, artifact báo toàn bộ thời gian rollout.

| Arm | Những gì planner được dùng thêm |
|---|---|
| CV | Dự đoán CV từ trạng thái causal hiện tại |
| OBJ-T | Dự đoán OBJ-T từ snapshot causal hiện tại |
| future_obs | Biết local observations và thời điểm sample tương lai, vẫn lấy kỳ vọng trên trễ |
| future_both | Biết cả observations và kết quả giao gói trong tương lai |

Hai arm future là tham chiếu có thông tin vượt trội. Beam search chỉ tìm được một lời giải trong shortlist.
Horizon 1 là baseline greedy có cùng thông tin, nội dung wire và trạng thái receiver với các horizon dài hơn.
Q3 hiện có dùng 20 link và cap per-link, nên phải viết lại baseline dưới cùng uplink trước khi so định lượng với Q3.

Message thực thi luôn là cùng loại OBJ-T update qua encode/decode. Mỗi gói có header 27 bit và update 66 bit,
được làm tròn thành **96 bit truyền**. SKIP tốn 0 bit. Giới hạn tài nguyên giống nhau, số bit thực tế được báo riêng.
So horizon ở cùng cap là bước đầu. Kết luận hiệu quả theo bit cần đường Pareto matched-rate ở bước đầy đủ.
Trễ mỗi gói là uniform 0/1/2 frame, dùng stream thật riêng với stream lấy mẫu của causal planner.
Kỳ vọng của planner dùng ba rollout Monte Carlo với stream riêng, dùng chung các draw giữa candidate actions.
Đây là ước lượng hữu hạn. Cần kiểm tra độ nhạy theo số rollout nếu kết quả đủ để mở validation.

## Rollout và mục tiêu

Trạng thái gồm bảng track đã nhận và các gói đang bay. Mỗi gói đến đúng frame, chỉ cập nhật nếu timestamp mới hơn.
Track nhận được giữ tối đa 5 s, được ngoại suy và fusion ở từng frame. Bảng này tồn tại qua nhiều quyết định.
Rollout causal mô phỏng những track hiện có, dự đoán cả nội dung các gói có thể gửi tiếp. Các birth tương lai chỉ
xuất hiện sau khi quan sát thật tới. Tham chiếu future được xem các birth tương lai.

Planner tối thiểu hóa tích phân risk proxy theo thời gian dự đoán. Tập mục tiêu proxy là hợp các track causal đã
fusion, không có nhãn GT. Risk là khoảng cách tới estimate gần nhất cộng 0,25 lần độ lệch chuẩn, chia 4 m và chặn
ở 1. Đây là proxy phục vụ debug. Báo AP, recall G4 ở cùng precision của own-view và actual bytes từ evaluator.
Horizon dài bị giới hạn bởi kết thúc scene, memory 5 s và miền hỗ trợ dự đoán OBJ-T 6,5 s. Báo thời gian horizon
thực tế. Pilot chưa đo AMOTA, ID switches hay năng lượng vô tuyến.

## Kiểm tra và quyết định

Trước pilot, kiểm tra bất biến causal khi thay dữ liệu tương lai, codec, cập nhật OOSM, expiry và duy trì state.
Nếu smoke đạt, chạy bốn scene với toàn bộ arm. Báo cả kết quả âm, thời gian planner và số hành động khác nhau.
Kết quả pilot dùng để chốt proxy, candidate set, baseline và ngân sách cho validation. Mọi kết luận headroom cần
phân biệt hạn chế search, proxy, mô hình dự đoán và thông tin tương lai. Nhánh A-D tiếp tục có tiêu chí riêng.

Kết quả nằm trong `runs/swarmwm/planning/`. Launcher `runs/swarmwm/scripts/planning_pilot.sh` hỗ trợ smoke/pilot,
khóa file chống chạy trùng, dùng một worker CPU cho smoke và hai worker cho pilot.

## Ghi nhận triển khai

Smoke đầu tiên hoàn tất trên scene_0000. Kiểm tra sau smoke phát hiện H1 cần đuôi đánh giá để tính gói trễ.
Đã bổ sung đuôi hai frame, thêm regression test và khởi động lại pilot trước khi có kết quả bốn scene.
Log lần đầu được giữ ở `initial_no_tail.log`; số smoke đầu tiên chỉ dùng kiểm tra kỹ thuật.
Protocol và mã nguồn sau sửa được ghi SHA-256 trong `runs/swarmwm/planning/manifest.json`.
Pilot đầu tiên có đuôi đánh giá dừng tại scene thứ hai do mã chấm mới lọc lặp lại danh sách object lỗi.
Đã dùng trực tiếp nhóm đã lọc của Coverage2 và chạy lại toàn bộ bốn scene. Log lỗi giữ ở
`initial_group_filter.log`. Pipeline vừa sửa vẫn dùng nguyên quy tắc loại annotation lỗi của Coverage2.
