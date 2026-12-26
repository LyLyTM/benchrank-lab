# benchrank-lab

Thiết kế thí nghiệm và cách chấm điểm định hình xếp hạng benchmark
như thế nào: một bảng xếp hạng là ma trận điểm mô hình × task, thứ tự
công bố là thứ tự của trung bình thường, và lab dựng lại bảng xếp hạng
đó dưới các thiết kế khác (bootstrap task, tập con task, trọng số
theo loại task, task trùng lặp, đổi thang đo, thêm mô hình dự thi) và
các quy tắc chấm khác (trung vị, trung bình cắt ngọn, hạng giữa,
chuẩn hoá từng task, tỉ lệ thắng từng cặp), đo **exact bằng số học
Fraction** tần suất cặp dẫn đầu đảo ngược, tần suất leader đổi, và cỡ
tập ứng viên tốt nhất. Thư viện chuẩn Python thuần, không phụ thuộc
ngoài.

Nguồn cảm hứng: Tian Cai, Gangxuan Zhou, Zhong-Qi Fan, Alfred Wei
Chieh Kow, Guo-Yue Lv, *Experimental design and scoring shape model
rankings across biological AI benchmarks*, arXiv:2612.40659 (nộp
24/12/2026). Lab chỉ đọc abstract; hình thức hoá dưới đây là của lab,
không tái lập 6 benchmark/16 cấu hình, thủ tục tập tin cậy hay phép
chiếu ProteinGym của tác giả. Các con số của abstract (12/16 cấu hình
không xác định được mô hình tốt nhất duy nhất, trung vị 16% cặp dẫn
đầu đổi thứ tự, cặp đã phân giải đảo 4% so với 32% cặp chưa phân
giải, leader mới thuộc tập ứng viên gốc trong trung vị 99% lần dựng
lại) là khẳng định của tác giả, lab không kiểm chứng chúng trên dữ
liệu thật.

## Hình thức hoá

Ma trận điểm hữu tỉ, hàng là mô hình, cột là task, điểm cao là tốt.
Xếp hạng công bố = thứ tự trung bình thường trên các task. Hai ma
trận đồ chơi chính:

- **Chuyên gia** (5 mô hình × 6 task, 3 loại task × 2): A/C/D mỗi mô
  hình sở hữu một loại task, B cân bằng mọi task, E vọt lên ở task
  xen kẽ. Trung bình công bố: C 75,67, B = D 75,5, A 74,33, E 72,5 —
  leader hơn á quân đúng 1/6 điểm.
- **Nhất quán** (5 × 8): A > B > C > D ở gần như mọi task, E vọt xen
  kẽ; dùng để tách cặp đã phân giải khỏi cặp chưa phân giải.

Mọi census liệt kê trọn không gian hữu hạn thay vì lấy mẫu: bootstrap
task theo đa tập với trọng số đa thức (bằng đúng liệt kê mọi dãy lấy
mẫu có hoàn lại), mọi tập con task, mọi điểm lưới trọng số simplex
k/d (trọng số đều trên điểm lưới — census lựa chọn chấm điểm, không
phải rút đều theo thể tích simplex), và mọi phép lật dấu hiệu từng
task cho kiểm định phân giải. Cặp được gọi là *đã phân giải* khi
p-value lật dấu hai phía ≤ alpha và chênh lệch trung bình khác 0 (định
nghĩa của lab); *tập ứng viên* là các mô hình không bị leader nào
thắng theo cặp đã phân giải. Xác suất đảo cặp bootstrap ở T lớn tính
bằng DP chập phân phối tổng hiệu (exact), vì census đa tập đầy đủ
phình theo C(2T-1, T-1). Float chỉ xuất hiện khi in và ở căn bậc hai
tỉ lệ độ phân giải trong phép chiếu phân bổ task.

## Phát hiện chính (benchmark 10 bảng, ~11 giây)

- **Leader công bố gần như không có ý nghĩa ở ma trận chuyên gia**:
  census bootstrap task cho tín dụng leader C 31,0%, D 29,4%, A
  26,7%, E 10,6% — và B, mô hình cân bằng đứng nhì trung bình, chỉ
  2,3%. Bootstrap trung bình thưởng cho đỉnh nhọn: mẫu lại trúng loại
  task sở hữu thì chuyên gia vọt lên, còn B không bao giờ vọt. Tỉ lệ
  đảo cặp trung bình 36,3%, kỳ vọng 4,15/10 cặp đổi thứ tự, xác suất
  leader bootstrap là leader công bố chỉ 31,2%.
- **Quy tắc chấm đổi leader và đổi cả nửa bảng**: trung vị đảo 6/10
  cặp so với trung bình và đưa B lên đầu; 5/9 quy tắc (trung vị, cắt
  ngọn, min, hạng giữa, tỉ lệ thắng) chọn B, trung bình/max/min-max
  chọn C, chuẩn hoá theo max chọn D. "Mô hình tốt nhất" là hàm của
  quy tắc chấm trước khi là tính chất của mô hình.
- **Thiết kế và chấm điểm chồng lấp mạnh, không cộng dồn**: tỉ lệ cặp
  đổi thứ tự là 41,5% khi chỉ đổi thiết kế (bootstrap), 23,3% khi chỉ
  đổi quy tắc chấm, nhưng 40,1% khi đổi cả hai — tương tác −24,8 điểm
  phần trăm. Hai nguồn bất định lật cùng những cặp chưa phân giải đó;
  cộng hai con số riêng lẻ sẽ đếm trùng.
- **Không cặp nào phân giải được ở ma trận chuyên gia, kể cả alpha =
  1/5**: p-value lật dấu nhỏ nhất là 0,656 vì hiệu từng task đổi dấu
  liên tục — chênh lệch trung bình 3 điểm (B-E, D-E) vẫn không phân
  giải nổi khi dấu hiệu không nhất quán. Tập ứng viên là cả 5 mô
  hình. Sàn p-value của kiểm định lật dấu là 2/2^T (1/32 tại T = 6),
  nhưng ràng buộc thật ở đây là tính nhất quán dấu, không phải sàn.
- **Khi dấu hiệu nhất quán, phân giải tách bạch đúng như abstract mô
  tả**: ma trận nhất quán có 7/10 cặp đã phân giải với tỉ lệ đảo
  bootstrap trung bình 0,0008%, 3 cặp chưa phân giải đảo 18,6%. Tập
  ứng viên là {A, E} — E ở lại dù kém A 2,875 điểm trung bình, vì E
  thắng A ở nửa số task; leader bootstrap là A 87,5%/E 12,5%, gần
  như luôn nằm trong tập ứng viên.
- **Loại task mới nguy hiểm hơn thí nghiệm mới cùng loại**: bootstrap
  trong từng loại task đổi 2,57/10 cặp, trong khi lưới trọng số theo
  loại đổi 4,11/10 và bỏ một loại đổi 3,83/10. Leader cũng khác hẳn:
  trong-loại E dẫn đầu 32,8% (đỉnh xen kẽ được mẫu lại trúng), còn
  trọng số loại B và E không bao giờ dẫn đầu (0%) — mô hình cân bằng
  chỉ thắng khi quy tắc chấm thưởng tính cân bằng, không thắng bằng
  cách trộn lại các loại task.
- **Trọng số task tập trung một chút là đủ lật bảng**: trên lưới trọng
  số d = 6, tỉ lệ cặp đổi là 0% tại trọng số đều, nhảy lên 40,8% ngay
  khi task nặng nhất chiếm 1/3, rồi bão hoà quanh 43–46% tới trọng số
  1. Mọi độ mịn lưới d = 2..12 cho tỉ lệ đổi 42–46% và B dẫn đầu tối
  đa 1,8% — kết luận không phải artefact của lưới.
- **Thêm task vào loại ít đại diện nhất thu hẹp độ phân giải gần gấp
  đôi so với giữ tỉ lệ**: 3 loại task có 20/4/2 task, thêm 50 task,
  giữ tỉ lệ hiện tại thu hẹp độ phân giải 42,2%, dồn vào loại ít nhất
  thu hẹp 61,5% (cùng chiều khẳng định ProteinGym của abstract:
  27% so với 10%, ở đây là mô hình phân tầng của lab). Khi phương sai
  từng loại chênh nhau (100/400/25), tham lam theo phương sai còn
  thắng dồn vào loại ít nhất: 63,0% so với 57,9% — "ít đại diện nhất"
  là heuristic tốt, không phải tối ưu.
- **Chuẩn hoá theo khoảng quan sát làm xếp hạng phụ thuộc người dự
  thi**: thêm một mô hình yếu điểm 50 mọi task vào quy tắc min-max
  đảo 4/10 cặp gốc và đổi leader C → D, dù mô hình mới đứng cuối;
  thêm mô hình 0 đảo 3/10 cặp. Trung bình thường miễn nhiễm tuyệt
  đối (0 cặp đổi với mọi mô hình thêm vào) — cái giá của chuẩn hoá
  là tính độc lập với tập dự thi. Tương tự, nhân đôi thang đo một
  task lật leader trung bình C → A trong khi hạng giữa không đổi, và
  nhân bản một task một lần (trọng số 2/7) cũng lật leader sang A:
  task tương quan/trùng lặp là trọng số ẩn.
- **Thêm task cùng loại chữa rất chậm**: nhân bản toàn bộ thiết kế
  T = 6 → 48 task chỉ đưa tỉ lệ đảo cặp 36,3% → 23,2% (DP exact),
  vì chênh lệch trung bình nhỏ so với phương sai hiệu giữa các loại
  task. Số lượng task không thay được độ phủ loại task và tính nhất
  quán dấu.

## Chạy

```bash
python3 -m unittest discover -s tests   # 29 test
python3 -m benchmarks.bench             # 10 bảng exact, ~11 giây
```

## Giới hạn

Hai ma trận đồ chơi tự chế, không phải dữ liệu benchmark thật; mọi
con số là tính chất của các ma trận đó dưới census đã nêu, không phải
ước lượng cho benchmark sinh học nào. Kiểm định phân giải lật dấu và
tập ứng viên là định nghĩa của lab, không phải thủ tục của bài gốc.
Bootstrap task coi các task hoán đổi được; task tương quan trong cùng
loại chỉ được mô hình hoá qua census trong-loại/trọng số loại. Lưới
trọng số đều trên điểm lưới không phải phân phối đều trên simplex.
Phép chiếu phân bổ giả định ước lượng trung bình đều theo loại và
phương sai từng loại biết trước.

## English summary

Exact-arithmetic lab on how benchmark design and scoring rules shape
model rankings, inspired by Cai et al., arXiv:2612.40659 (abstract
only; the formalisation and toy matrices are the lab's own). A
leaderboard is a rational score matrix ranked by plain mean; the lab
rebuilds it under task bootstrap/subset/weight-grid censuses, nine
scoring rules, sign-flip resolution tests, candidate-best sets,
task-kind reweighting, entrant-pool and scale edits, and a stratified
task-allocation projection — all with `Fraction` censuses, no
sampling. Headline findings: on a specialist matrix the published
leader keeps only 31% bootstrap leader credit while the balanced
runner-up gets 2.3%; median scoring flips 6/10 pairs; design and
scoring uncertainty overlap strongly (41.5% + 23.3% separately, 40.1%
together); no pair resolves when per-task differences flip sign,
while consistent pairs reverse at 0.0008% vs 18.6% for unresolved
ones; new task kinds destabilise rankings more than new experiments
of known kinds; adding tasks to the least represented types narrows
resolution 61.5% vs 42.2% for proportional allocation; min-max
normalisation lets a last-place entrant flip 4/10 original pairs.

## License

MIT
