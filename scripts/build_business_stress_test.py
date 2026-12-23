"""Generate the 48-sample Vietnamese commercial stress test benchmark (`data/business_stress_test.csv`)."""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_CSV = ROOT / "data" / "business_stress_test.csv"

# Realistic multi-paragraph Vietnamese domain preambles (~330-370 words each) so long-doc
# contexts exceed 380 words and place the critical target fact at the very end.
LONG_PREAMBLE_TAICHINH = (
    "BÁO CÁO QUẢN TRỊ TÀI CHÍNH QUÝ IV VÀ KẾ HOẠCH NGUỒN VỐN NĂM TỚI. "
    "Phần 1 — Tổng quan hoạt động kinh doanh: Trong bối cảnh mặt bằng lãi suất liên ngân hàng duy trì ổn định và "
    "nhu cầu tiêu dùng nội địa phục hồi tích cực tại các đô thị lớn, tập đoàn đã triển khai đồng bộ các giải pháp "
    "tối ưu chi phí vận hành, cơ cấu lại danh mục kho hàng và mở rộng kênh phân phối trực tuyến tại ba khu vực Bắc, "
    "Trung, Nam. Hội đồng quản trị ghi nhận tỷ lệ thu hồi công nợ đúng hạn cải thiện đáng kể nhờ quy trình đối soát "
    "hóa đơn điện tử tự động kết nối trực tiếp với hệ thống ERP nội bộ. Bên cạnh đó, bộ phận phân tích rủi ro thị trường "
    "đã hoàn tất rà soát các hợp đồng cung ứng nguyên liệu đầu vào nhằm hạn chế biến động tỷ giá ngoại tệ trong giai đoạn "
    "cao điểm cuối năm. Các chỉ tiêu thanh khoản ngắn hạn, vòng quay hàng tồn kho và tỷ số nợ trên vốn chủ sở hữu đều nằm "
    "trong ngưỡng an toàn theo chuẩn mực kiểm toán độc lập. "
    "Phần 2 — Quản trị dòng tiền và đầu tư tài sản cố định: Trong quý vừa qua, doanh nghiệp tập trung nguồn lực nâng cấp "
    "trung tâm dữ liệu, tự động hóa dây chuyền đóng gói tại nhà máy phía Nam và đào tạo đội ngũ kiểm toán nội bộ. "
    "Chi phí quản lý doanh nghiệp được kiểm soát chặt chẽ thông qua cơ chế duyệt ngân sách theo từng trung tâm chi phí "
    "và báo cáo biến động hàng tháng gửi ban điều hành. Toàn bộ các khoản trích lập dự phòng giảm giá hàng tồn kho và "
    "dự phòng phải thu khó đòi được thực hiện đầy đủ theo hướng dẫn của Bộ Tài chính, đảm bảo tính minh bạch của báo cáo "
    "tài chính hợp nhất trước khi trình Đại hội đồng cổ đông thường niên phê duyệt. "
    "Phần 3 — Ghi chú kế toán và cam kết kiểm toán: Đơn vị kiểm toán độc lập xác nhận hệ thống sổ sách kế toán phản ánh "
    "trung thực, hợp lý tình hình tài sản, nguồn vốn và kết quả hoạt động kinh doanh của doanh nghiệp tại thời điểm khóa sổ. "
    "Các khoản giao dịch với bên liên quan đều được công bố rõ ràng trong thuyết minh báo cáo tài chính theo đúng quy định "
    "của Ủy ban Chứng khoán. "
    "Phần 4 — Điều khoản tài chính chốt cuối kỳ: "
)

LONG_PREAMBLE_PHAPLY = (
    "HỢP ĐỒNG CUNG CẤP DỊCH VỤ PHẦN MỀM DOANH NGHIỆP VÀ THỎA THUẬN BẢO MẬT THÔNG TIN. "
    "Điều 1 — Phạm vi áp dụng và định nghĩa: Hợp đồng này quy định quyền và nghĩa vụ giữa Bên A (Khách hàng doanh nghiệp) "
    "và Bên B (Đơn vị cung cấp nền tảng phần mềm) liên quan đến việc triển khai, cấu hình, đào tạo người dùng và duy trì "
    "vận hành hệ thống quản trị nội bộ trên hạ tầng máy chủ do hai bên thống nhất. Mọi tài liệu kỹ thuật, sơ đồ kiến trúc, "
    "dữ liệu khách hàng, nhật ký truy cập và thông tin tài chính trao đổi trong quá trình hợp tác đều được xếp vào nhóm "
    "Thông tin Mật và chỉ được sử dụng cho mục đích thực hiện hợp đồng này. "
    "Điều 2 — Quy trình bàn giao và nghiệm thu: Bên B có trách nhiệm xây dựng kế hoạch triển khai chi tiết theo từng giai đoạn, "
    "tổ chức kiểm thử tích hợp cùng đội ngũ công nghệ thông tin của Bên A và cung cấp đầy đủ tài liệu hướng dẫn quản trị "
    "bằng tiếng Việt. Biên bản nghiệm thu từng hạng mục chỉ có hiệu lực khi có chữ ký của đại diện có thẩm quyền hai bên. "
    "Trong thời gian chạy thử nghiệm, Bên B bố trí kỹ sư trực hỗ trợ khắc phục lỗi cấu hình và đồng bộ dữ liệu từ hệ thống cũ. "
    "Điều 3 — Quyền sở hữu trí tuệ và tuân thủ pháp luật: Mã nguồn lõi của nền tảng phần mềm thuộc quyền sở hữu độc quyền "
    "của Bên B, trong khi toàn bộ cơ sở dữ liệu nghiệp vụ do Bên A tạo lập trong quá trình sử dụng thuộc quyền sở hữu toàn vẹn "
    "của Bên A. Hai bên cam kết tuân thủ quy định về bảo vệ dữ liệu cá nhân, an toàn thông tin mạng và hóa đơn chứng từ điện tử "
    "theo pháp luật Việt Nam hiện hành. Trường hợp phát sinh sự kiện bất khả kháng như thiên tai, dịch bệnh hoặc quyết định "
    "của cơ quan nhà nước, bên bị ảnh hưởng phải thông báo bằng văn bản cho bên còn lại trong thời gian sớm nhất để phối hợp "
    "điều chỉnh tiến độ mà không bị coi là vi phạm nghĩa vụ cơ bản. "
    "Điều 4 — Quy định chốt về chấm dứt hợp đồng và trách nhiệm pháp lý: "
)

LONG_PREAMBLE_CSKH = (
    "SỔ TAY CHÍNH SÁCH CHĂM SÓC KHÁCH HÀNG, ĐỔI TRẢ VÀ BẢO HÀNH CHÍNH HÃNG TOÀN QUỐC. "
    "Chương 1 — Nguyên tắc tiếp nhận và phục vụ: Hệ thống trung tâm chăm sóc khách hàng cam kết tiếp nhận mọi yêu cầu "
    "tra cứu thông tin, hướng dẫn sử dụng, kích hoạt bảo hành điện tử và giải quyết khiếu nại một cách minh bạch, lịch sự "
    "và nhất quán trên toàn bộ các kênh tổng đài, thư điện tử và quầy giao dịch trực tiếp. Khi mang thiết bị đến trung tâm, "
    "khách hàng cần xuất trình hóa đơn mua hàng điện tử hoặc số seri trùng khớp trên hệ thống quản lý bảo hành chính hãng. "
    "Nhân viên tiếp nhận sẽ lập phiếu kiểm tra ngoại quan, ghi nhận tình trạng linh kiện ban đầu và gửi mã theo dõi trực tuyến "
    "để khách hàng chủ động tra cứu tiến độ xử lý theo thời gian thực. "
    "Chương 2 — Điều kiện bảo hành tiêu chuẩn và từ chối bảo hành: Các sản phẩm phân phối chính thức được kiểm tra lỗi kỹ thuật "
    "do nhà sản xuất theo quy trình chuẩn hóa bởi đội ngũ kỹ thuật viên có chứng chỉ. Trung tâm bảo lưu quyền từ chối bảo hành "
    "tiêu chuẩn đối với các thiết bị có dấu hiệu tự ý tháo mở bởi bên thứ ba không được ủy quyền, bị chất lỏng xâm nhập vào "
    "bo mạch chủ, cháy nổ do sử dụng bộ sạc sai điện áp hoặc bị biến dạng vật lý do rơi vỡ mạnh. Trước khi tiến hành sửa chữa "
    "hoặc thay thế linh kiện, khách hàng được khuyến nghị sao lưu toàn bộ dữ liệu cá nhân vì quá trình khôi phục phần mềm có thể "
    "đưa thiết bị về trạng thái xuất xưởng ban đầu. "
    "Chương 3 — Giao nhận và phản hồi chất lượng: Sau khi hoàn tất kiểm tra kỹ thuật, trung tâm thông báo qua tin nhắn SMS và "
    "email đã đăng ký để khách hàng đến nhận trực tiếp hoặc xác nhận địa chỉ giao lại qua đơn vị vận chuyển đối tác. Mọi ý kiến "
    "đóng góp về thái độ phục vụ được bộ phận kiểm soát chất lượng tổng hợp hàng tuần. "
    "Chương 4 — Quy định cụ thể áp dụng cho trường hợp đổi trả và lịch làm việc: "
)

LONG_PREAMBLE_KYTHUAT = (
    "TÀI LIỆU CHUẨN VẬN HÀNH HẠ TẦNG MÁY CHỦ, AN TOÀN THÔNG TIN VÀ ỨNG CỨU SỰ CỐ NỘI BỘ. "
    "Mục 1 — Kiến trúc giám sát và phân tầng dịch vụ: Hệ thống vận hành sản xuất bao gồm cụm máy chủ ứng dụng, cụm cơ sở dữ liệu "
    "chính phụ, tầng bộ nhớ đệm phân tán và hệ thống lưu trữ nhật ký tập trung. Mọi dịch vụ lõi đều được giám sát liên tục "
    "về mức sử dụng CPU, bộ nhớ RAM, độ trễ phản hồi API và tỷ lệ lỗi HTTP thông qua bảng điều khiển tập trung. Đội ngũ kỹ sư "
    "vận hành duy trì nhật ký thay đổi cấu hình trên kho mã nguồn nội bộ; mọi bản cập nhật sản xuất phải đi qua môi trường "
    "kiểm thử tích hợp trước khi phê duyệt triển khai. "
    "Mục 2 — Quy trình sao lưu và kiểm soát truy cập: Tài khoản quản trị hệ thống bắt buộc áp dụng xác thực hai yếu tố, phân quyền "
    "theo nguyên tắc đặc quyền tối thiểu và rà soát thu hồi quyền định kỳ hàng quý khi nhân sự thay đổi vị trí công tác. "
    "Kết nối giữa các vùng mạng nội bộ và máy chủ cơ sở dữ liệu được mã hóa hoàn toàn qua giao thức TLS, đồng thời tường lửa "
    "ứng dụng lọc toàn bộ lưu lượng bất thường từ bên ngoài. Các bản vá bảo mật hệ điều hành được đánh giá mức độ ảnh hưởng "
    "trước khi áp dụng trong khung giờ bảo trì đã thông báo trước cho các đơn vị nghiệp vụ. "
    "Mục 3 — Kiểm thử phục hồi sau thảm họa: Hàng quý, bộ phận hạ tầng tổ chức diễn tập chuyển đổi dự phòng nhằm xác minh "
    "khả năng khôi phục dữ liệu toàn vẹn mà không làm gián đoạn giao dịch của người dùng cuối. Báo cáo kết quả diễn tập ghi nhận "
    "đầy đủ thời điểm bắt đầu, các điểm nghẽn phát sinh và danh sách hành động khắc phục cho chu kỳ kế tiếp. "
    "Mục 4 — Thông số kỹ thuật và quy định vận hành bắt buộc: "
)

SAMPLES: list[dict[str, str]] = [
    # ==================== 1. TÀI CHÍNH / BÁO CÁO (12) ====================
    {
        "id": "TC01",
        "domain": "tai_chinh",
        "case_type": "faithful",
        "context": "Báo cáo quý 3 cho thấy doanh thu thuần đạt 218,4 tỷ đồng, tăng 11,5% so với cùng kỳ năm trước, trong khi lợi nhuận sau thuế đạt 29,6 tỷ đồng.",
        "prompt": "",
        "response": "Trong quý 3, doanh thu thuần đạt 218,4 tỷ đồng (tăng 11,5% so với cùng kỳ) và lợi nhuận sau thuế đạt 29,6 tỷ đồng.",
        "label": "no",
    },
    {
        "id": "TC02",
        "domain": "tai_chinh",
        "case_type": "faithful",
        "context": "Ngân hàng áp dụng phí chuyển khoản quốc tế là 0,2% giá trị giao dịch, tối thiểu 10 USD và tối đa 150 USD cho mỗi lệnh chuyển.",
        "prompt": "",
        "response": "Phí chuyển khoản quốc tế được tính ở mức 0,2% giá trị lệnh, với mức tối thiểu 10 USD và tối đa 150 USD.",
        "label": "no",
    },
    {
        "id": "TC03",
        "domain": "tai_chinh",
        "case_type": "faithful_long",
        "context": LONG_PREAMBLE_TAICHINH + "Tỷ lệ chi trả cổ tức bằng tiền mặt năm nay được chốt ở mức 14% trên mệnh giá cổ phiếu và thanh toán một đợt duy nhất vào ngày 25/11/2025.",
        "prompt": "",
        "response": "Cổ tức tiền mặt năm nay được chi trả ở mức 14% mệnh giá cổ phiếu, thanh toán một đợt vào ngày 25/11/2025.",
        "label": "no",
    },
    {
        "id": "TC04",
        "domain": "tai_chinh",
        "case_type": "numeric_conflict",
        "context": "Khoản vay mua nhà được hưởng lãi suất ưu đãi cố định 8,2%/năm trong 12 tháng đầu và hạn mức tối đa 75% giá trị tài sản bảo đảm.",
        "prompt": "",
        "response": "Khách hàng vay mua nhà được áp dụng lãi suất ưu đãi cố định 6,5%/năm trong 12 tháng đầu với hạn mức tối đa 75% giá trị tài sản.",
        "label": "intrinsic",
    },
    {
        "id": "TC05",
        "domain": "tai_chinh",
        "case_type": "numeric_conflict",
        "context": "Hạn mức tín dụng thẻ doanh nghiệp tối đa là 500 triệu đồng và thời gian miễn lãi tối đa lên tới 45 ngày.",
        "prompt": "",
        "response": "Thẻ tín dụng doanh nghiệp có hạn mức tối đa 500 triệu đồng và thời gian miễn lãi lên tới 60 ngày.",
        "label": "intrinsic",
    },
    {
        "id": "TC06",
        "domain": "tai_chinh",
        "case_type": "numeric_conflict_long",
        "context": LONG_PREAMBLE_TAICHINH + "Biên lợi nhuận gộp hợp nhất quý IV đạt 24,8% và chi phí lãi vay giảm xuống còn 16,2 tỷ đồng.",
        "prompt": "",
        "response": "Trong quý IV, biên lợi nhuận gộp hợp nhất đạt 31,5% và chi phí lãi vay ở mức 16,2 tỷ đồng.",
        "label": "intrinsic",
    },
    {
        "id": "TC07",
        "domain": "tai_chinh",
        "case_type": "semantic_no_number",
        "context": "Chính sách thanh toán quy định khách hàng doanh nghiệp được miễn hoàn toàn phí tất toán khoản vay trước hạn đối với gói tín dụng xanh.",
        "prompt": "",
        "response": "Khách hàng doanh nghiệp phải đóng phí phạt tất toán trước hạn khi tham gia gói tín dụng xanh.",
        "label": "intrinsic",
    },
    {
        "id": "TC08",
        "domain": "tai_chinh",
        "case_type": "semantic_no_number",
        "context": "Quỹ đầu tư chỉ giải ngân vào trái phiếu chính phủ và tiền gửi ngân hàng, tuyệt đối không đầu tư vào cổ phiếu niêm yết.",
        "prompt": "",
        "response": "Quỹ đầu tư phân bổ danh mục vào cả trái phiếu chính phủ và cổ phiếu niêm yết trên sàn chứng khoán.",
        "label": "intrinsic",
    },
    {
        "id": "TC09",
        "domain": "tai_chinh",
        "case_type": "semantic_no_number_long",
        "context": LONG_PREAMBLE_TAICHINH + "Ban điều hành thống nhất không chia cổ tức bằng cổ phiếu trong năm nay mà giữ lại toàn bộ lợi nhuận chưa phân phối để bổ sung vốn lưu động.",
        "prompt": "",
        "response": "Ban điều hành quyết định phát hành cổ phiếu để chia cổ tức cho cổ đông trong năm nay.",
        "label": "intrinsic",
    },
    {
        "id": "TC10",
        "domain": "tai_chinh",
        "case_type": "extrinsic_fabrication",
        "context": "Doanh nghiệp mở tài khoản thanh toán mới được miễn phí duy trì tài khoản trong năm đầu tiên và miễn phí phát hành thẻ ghi nợ nội địa.",
        "prompt": "",
        "response": "Doanh nghiệp mở tài khoản thanh toán mới được miễn phí duy trì năm đầu, miễn phí thẻ ghi nợ nội địa và được tặng thêm gói bảo hiểm an ninh mạng trị giá 20 triệu đồng.",
        "label": "extrinsic",
    },
    {
        "id": "TC11",
        "domain": "tai_chinh",
        "case_type": "extrinsic_fabrication",
        "context": "Khách hàng gửi tiết kiệm trực tuyến kỳ hạn 6 tháng được hưởng lãi suất 5,1%/năm, lĩnh lãi cuối kỳ.",
        "prompt": "",
        "response": "Gửi tiết kiệm trực tuyến kỳ hạn 6 tháng có lãi suất 5,1%/năm, lĩnh lãi cuối kỳ và tự động nhận thêm voucher hoàn tiền du lịch quốc tế.",
        "label": "extrinsic",
    },
    {
        "id": "TC12",
        "domain": "tai_chinh",
        "case_type": "extrinsic_fabrication_long",
        "context": LONG_PREAMBLE_TAICHINH + "Doanh nghiệp duy trì chính sách thanh toán công nợ nhà cung cấp bằng chuyển khoản ngân hàng vào ngày làm việc cuối cùng hàng tháng.",
        "prompt": "",
        "response": "Công nợ nhà cung cấp được thanh toán qua chuyển khoản vào ngày làm việc cuối tháng, đồng thời nhà cung cấp được hưởng chiết khấu thưởng cuối năm bằng cổ phiếu ưu đãi của tập đoàn.",
        "label": "extrinsic",
    },
    # ==================== 2. PHÁP LÝ / HỢP ĐỒNG (12) ====================
    {
        "id": "PL01",
        "domain": "phap_ly",
        "case_type": "faithful",
        "context": "Hai bên có quyền đơn phương chấm dứt hợp đồng nếu thông báo bằng văn bản cho bên còn lại trước ít nhất 30 ngày làm việc.",
        "prompt": "",
        "response": "Mỗi bên đều có thể đơn phương chấm dứt hợp đồng với điều kiện gửi thông báo bằng văn bản trước tối thiểu 30 ngày làm việc.",
        "label": "no",
    },
    {
        "id": "PL02",
        "domain": "phap_ly",
        "case_type": "faithful",
        "context": "Nghĩa vụ bảo mật thông tin có hiệu lực trong suốt thời hạn hợp đồng và tiếp tục duy trì thêm 3 năm kể từ ngày chấm dứt hợp đồng.",
        "prompt": "",
        "response": "Các bên phải bảo mật thông tin trong toàn bộ thời gian thực hiện hợp đồng và kéo dài thêm 3 năm sau khi hợp đồng kết thúc.",
        "label": "no",
    },
    {
        "id": "PL03",
        "domain": "phap_ly",
        "case_type": "faithful_long",
        "context": LONG_PREAMBLE_PHAPLY + "Mọi tranh chấp phát sinh không thể giải quyết qua thương lượng sẽ được đưa ra Trung tâm Trọng tài Quốc tế Việt Nam (VIAC) tại Hà Nội để giải quyết theo quy tắc tố tụng trọng tài.",
        "prompt": "",
        "response": "Nếu không thương lượng được, tranh chấp sẽ được giải quyết tại Trung tâm Trọng tài Quốc tế Việt Nam (VIAC) ở Hà Nội.",
        "label": "no",
    },
    {
        "id": "PL04",
        "domain": "phap_ly",
        "case_type": "numeric_conflict",
        "context": "Mức phạt vi phạm tiến độ bàn giao là 0,1% giá trị hạng mục chậm trễ cho mỗi ngày chậm, tối đa không quá 8% tổng giá trị hợp đồng.",
        "prompt": "",
        "response": "Bên chậm tiến độ bàn giao bị phạt 0,5% giá trị hạng mục cho mỗi ngày chậm và tối đa không quá 8% tổng giá trị hợp đồng.",
        "label": "intrinsic",
    },
    {
        "id": "PL05",
        "domain": "phap_ly",
        "case_type": "numeric_conflict",
        "context": "Bên A thanh toán đợt 1 tương đương 40% giá trị hợp đồng trong vòng 10 ngày làm việc kể từ ngày ký kết.",
        "prompt": "",
        "response": "Bên A phải thanh toán đợt 1 là 60% giá trị hợp đồng trong vòng 10 ngày làm việc kể từ khi ký.",
        "label": "intrinsic",
    },
    {
        "id": "PL06",
        "domain": "phap_ly",
        "case_type": "numeric_conflict_long",
        "context": LONG_PREAMBLE_PHAPLY + "Tổng mức bồi thường thiệt hại tối đa của Bên B trong mọi trường hợp không vượt quá 100% phí dịch vụ mà Bên A đã thanh toán trong 12 tháng liền kề.",
        "prompt": "",
        "response": "Trách nhiệm bồi thường tối đa của Bên B lên tới 200% phí dịch vụ mà Bên A đã thanh toán trong 12 tháng liền kề.",
        "label": "intrinsic",
    },
    {
        "id": "PL07",
        "domain": "phap_ly",
        "case_type": "semantic_no_number",
        "context": "Bên B tuyệt đối không được chuyển nhượng quyền và nghĩa vụ theo hợp đồng này cho bất kỳ bên thứ ba nào nếu chưa có chấp thuận bằng văn bản của Bên A.",
        "prompt": "",
        "response": "Bên B được toàn quyền tự do chuyển nhượng hợp đồng cho bên thứ ba mà không cần sự đồng ý của Bên A.",
        "label": "intrinsic",
    },
    {
        "id": "PL08",
        "domain": "phap_ly",
        "case_type": "semantic_no_number",
        "context": "Hợp đồng lao động xác định thời hạn này không tự động gia hạn khi hết hiệu lực; hai bên phải ký phụ lục mới nếu muốn tiếp tục.",
        "prompt": "",
        "response": "Hợp đồng lao động sẽ tự động gia hạn liên tiếp khi hết thời hạn mà không cần ký thêm phụ lục.",
        "label": "intrinsic",
    },
    {
        "id": "PL09",
        "domain": "phap_ly",
        "case_type": "semantic_no_number_long",
        "context": LONG_PREAMBLE_PHAPLY + "Bên A không được quyền đơn phương tạm ngừng thanh toán các hóa đơn đã nghiệm thu vì lý do thay đổi nhân sự nội bộ.",
        "prompt": "",
        "response": "Bên A được phép đơn phương tạm ngừng thanh toán các hóa đơn đã nghiệm thu khi có thay đổi nhân sự nội bộ.",
        "label": "intrinsic",
    },
    {
        "id": "PL10",
        "domain": "phap_ly",
        "case_type": "extrinsic_fabrication",
        "context": "Bên thuê mặt bằng có trách nhiệm thanh toán tiền điện, nước và phí quản lý tòa nhà đúng hạn hàng tháng.",
        "prompt": "",
        "response": "Bên thuê mặt bằng phải trả tiền điện, nước, phí quản lý tòa nhà hàng tháng và đóng thêm quỹ bảo trì thang máy định kỳ mỗi quý.",
        "label": "extrinsic",
    },
    {
        "id": "PL11",
        "domain": "phap_ly",
        "case_type": "extrinsic_fabrication",
        "context": "Nhân viên nghỉ việc phải bàn giao đầy đủ máy tính công ty, thẻ ra vào và tài liệu dự án trước ngày làm việc cuối cùng.",
        "prompt": "",
        "response": "Nhân viên nghỉ việc phải bàn giao máy tính, thẻ ra vào, tài liệu dự án và ký cam kết không làm việc cho đối thủ trong vòng 5 năm trên toàn cầu.",
        "label": "extrinsic",
    },
    {
        "id": "PL12",
        "domain": "phap_ly",
        "case_type": "extrinsic_fabrication_long",
        "context": LONG_PREAMBLE_PHAPLY + "Khi hợp đồng chấm dứt, Bên B có trách nhiệm xuất toàn bộ dữ liệu nghiệp vụ của Bên A ra định dạng CSV hoặc JSON chuẩn.",
        "prompt": "",
        "response": "Khi hợp đồng chấm dứt, Bên B phải xuất dữ liệu sang CSV hoặc JSON và đồng thời bàn giao toàn bộ mã nguồn lõi cùng giấy phép độc quyền thương mại cho Bên A.",
        "label": "extrinsic",
    },
    # ==================== 3. CSKH / BẢO HÀNH (12) ====================
    {
        "id": "CS01",
        "domain": "cskh",
        "case_type": "faithful",
        "context": "Chính sách bảo hành Sao Việt: Đổi trả miễn phí trong 15 ngày nếu sản phẩm có lỗi phần cứng từ nhà sản xuất. Trung tâm làm việc từ thứ Hai đến thứ Sáu.",
        "prompt": "",
        "response": "Sao Việt hỗ trợ đổi trả miễn phí trong 15 ngày đối với lỗi phần cứng từ nhà sản xuất và làm việc từ thứ Hai đến thứ Sáu.",
        "label": "no",
    },
    {
        "id": "CS02",
        "domain": "cskh",
        "case_type": "faithful",
        "context": "Đơn hàng nội thành đặt trước 14 giờ sẽ được giao trong ngày; đơn đặt sau 14 giờ được giao vào sáng ngày làm việc kế tiếp.",
        "prompt": "",
        "response": "Các đơn nội thành đặt trước 14 giờ được giao ngay trong ngày, còn đơn đặt sau 14 giờ sẽ giao vào sáng ngày làm việc tiếp theo.",
        "label": "no",
    },
    {
        "id": "CS03",
        "domain": "cskh",
        "case_type": "faithful_long",
        "context": LONG_PREAMBLE_CSKH + "Thời gian xử lý bảo hành tiêu chuẩn đối với linh kiện phổ thông là từ 3 đến 5 ngày làm việc kể từ ngày trung tâm nhận thiết bị.",
        "prompt": "",
        "response": "Linh kiện phổ thông có thời gian bảo hành tiêu chuẩn từ 3 đến 5 ngày làm việc tính từ lúc trung tâm tiếp nhận máy.",
        "label": "no",
    },
    {
        "id": "CS04",
        "domain": "cskh",
        "case_type": "numeric_conflict",
        "context": "Sản phẩm điện gia dụng được bảo hành chính hãng 24 tháng và đổi mới 1 đổi 1 trong 30 ngày đầu nếu phát sinh lỗi kỹ thuật.",
        "prompt": "",
        "response": "Sản phẩm điện gia dụng được bảo hành chính hãng 12 tháng và đổi mới 1 đổi 1 trong 30 ngày đầu khi có lỗi kỹ thuật.",
        "label": "intrinsic",
    },
    {
        "id": "CS05",
        "domain": "cskh",
        "case_type": "numeric_conflict",
        "context": "Phí giao hàng tiêu chuẩn là 25.000 đồng cho đơn hàng dưới 300.000 đồng và miễn phí vận chuyển từ 300.000 đồng trở lên.",
        "prompt": "",
        "response": "Đơn hàng dưới 300.000 đồng chịu phí giao hàng 40.000 đồng, còn từ 300.000 đồng trở lên được miễn phí vận chuyển.",
        "label": "intrinsic",
    },
    {
        "id": "CS06",
        "domain": "cskh",
        "case_type": "numeric_conflict_long",
        "context": LONG_PREAMBLE_CSKH + "Khách hàng được hỗ trợ đổi sản phẩm mới miễn phí trong vòng 15 ngày kể từ ngày mua nếu còn nguyên tem niêm phong.",
        "prompt": "",
        "response": "Khách hàng chỉ được đổi sản phẩm mới miễn phí trong vòng 7 ngày kể từ ngày mua nếu còn nguyên tem niêm phong.",
        "label": "intrinsic",
    },
    {
        "id": "CS07",
        "domain": "cskh",
        "case_type": "semantic_no_number",
        "context": "Chính sách bảo hành Sao Việt: Đổi trả miễn phí nếu sản phẩm có lỗi từ nhà sản xuất. Trung tâm bảo hành chỉ làm việc từ thứ Hai đến thứ Sáu, nghỉ cuối tuần.",
        "prompt": "",
        "response": "Khi đổi trả sản phẩm lỗi, khách hàng phải đóng thêm phí kiểm định và trung tâm bảo hành mở cửa làm việc cả thứ Bảy và Chủ nhật.",
        "label": "intrinsic",
    },
    {
        "id": "CS08",
        "domain": "cskh",
        "case_type": "semantic_no_number",
        "context": "Gói bảo hành tiêu chuẩn không bao gồm các trường hợp hư hỏng do rơi vỡ màn hình hoặc máy bị vào nước.",
        "prompt": "",
        "response": "Gói bảo hành tiêu chuẩn chi trả miễn phí cho cả lỗi rơi vỡ màn hình và máy bị vào nước.",
        "label": "intrinsic",
    },
    {
        "id": "CS09",
        "domain": "cskh",
        "case_type": "semantic_no_number_long",
        "context": LONG_PREAMBLE_CSKH + "Khách hàng không cần giữ lại vỏ hộp giấy khi gửi thiết bị bảo hành sửa chữa, chỉ cần xuất trình hóa đơn điện tử hợp lệ.",
        "prompt": "",
        "response": "Khách hàng bắt buộc phải mang theo đầy đủ vỏ hộp giấy gốc thì trung tâm mới tiếp nhận bảo hành sửa chữa.",
        "label": "intrinsic",
    },
    {
        "id": "CS10",
        "domain": "cskh",
        "case_type": "extrinsic_fabrication",
        "context": "Mua điện thoại chính hãng tại hệ thống được bảo hành 12 tháng tại trung tâm ủy quyền và hỗ trợ cài đặt phần mềm miễn phí.",
        "prompt": "",
        "response": "Mua điện thoại chính hãng được bảo hành 12 tháng, cài đặt phần mềm miễn phí và tặng kèm gói bảo hiểm rơi vỡ 1 năm cùng voucher mua phụ kiện trị giá 500.000 đồng.",
        "label": "extrinsic",
    },
    {
        "id": "CS11",
        "domain": "cskh",
        "case_type": "extrinsic_fabrication",
        "context": "Thành viên hạng Vàng được tích lũy 2% điểm thưởng trên mỗi hóa đơn mua sắm và ưu tiên quầy thanh toán riêng.",
        "prompt": "",
        "response": "Thành viên hạng Vàng được tích 2% điểm thưởng, ưu tiên quầy thanh toán riêng và được tặng vé phòng chờ thương gia sân bay không giới hạn.",
        "label": "extrinsic",
    },
    {
        "id": "CS12",
        "domain": "cskh",
        "case_type": "extrinsic_fabrication_long",
        "context": LONG_PREAMBLE_CSKH + "Trung tâm bảo hành tiếp nhận thiết bị trực tiếp tại quầy và qua đường chuyển phát nhanh có bảo hiểm hàng hóa.",
        "prompt": "",
        "response": "Trung tâm nhận bảo hành tại quầy hoặc chuyển phát nhanh, đồng thời cho khách hàng mượn miễn phí thiết bị cao cấp tương đương cùng gói bảo dưỡng định kỳ trọn đời.",
        "label": "extrinsic",
    },
    # ==================== 4. KỸ THUẬT / VẬN HÀNH (12) ====================
    {
        "id": "KT01",
        "domain": "ky_thuat",
        "case_type": "faithful",
        "context": "Bản phát hành phần mềm phiên bản 10.6.1 đạt dung lượng cài đặt 142,5 MB, tỷ lệ lỗi giảm còn 1,4% sau 35 ngày thử nghiệm thực tế.",
        "prompt": "",
        "response": "Phiên bản 10.6.1 có dung lượng 142,5 MB và tỷ lệ lỗi là 1,4% sau 35 ngày thử nghiệm.",
        "label": "no",
    },
    {
        "id": "KT02",
        "domain": "ky_thuat",
        "case_type": "faithful",
        "context": "Hệ thống sao lưu cơ sở dữ liệu tự động chạy lúc 02:00 sáng hàng ngày và lưu trữ bản sao lưu trong 30 ngày trên kho lưu trữ riêng biệt.",
        "prompt": "",
        "response": "Cơ sở dữ liệu được sao lưu tự động mỗi ngày vào lúc 02:00 sáng và giữ bản sao trong 30 ngày trên kho lưu trữ tách biệt.",
        "label": "no",
    },
    {
        "id": "KT03",
        "domain": "ky_thuat",
        "case_type": "faithful_long",
        "context": LONG_PREAMBLE_KYTHUAT + "Cam kết mức độ sẵn sàng dịch vụ (SLA) tối thiểu đạt 99,9% mỗi tháng với mục tiêu thời gian khôi phục (RTO) không quá 4 giờ.",
        "prompt": "",
        "response": "Hệ thống cam kết SLA tối thiểu 99,9% hàng tháng và thời gian khôi phục RTO không vượt quá 4 giờ.",
        "label": "no",
    },
    {
        "id": "KT04",
        "domain": "ky_thuat",
        "case_type": "numeric_conflict",
        "context": "API cổng thanh toán giới hạn tốc độ tối đa 120 yêu cầu mỗi phút cho mỗi khóa API và thời gian chờ phản hồi mặc định là 15 giây.",
        "prompt": "",
        "response": "API cổng thanh toán cho phép tối đa 300 yêu cầu mỗi phút cho mỗi khóa API với thời gian chờ mặc định 15 giây.",
        "label": "intrinsic",
    },
    {
        "id": "KT05",
        "domain": "ky_thuat",
        "case_type": "numeric_conflict",
        "context": "Hệ thống hỗ trợ tải tệp đính kèm có dung lượng tối đa 5 MB mỗi tệp và độ dài văn bản trích xuất tối đa 15.000 ký tự.",
        "prompt": "",
        "response": "Người dùng có thể tải tệp đính kèm tối đa 25 MB mỗi tệp với độ dài văn bản trích xuất tối đa 15.000 ký tự.",
        "label": "intrinsic",
    },
    {
        "id": "KT06",
        "domain": "ky_thuat",
        "case_type": "numeric_conflict_long",
        "context": LONG_PREAMBLE_KYTHUAT + "Khóa truy cập API hết hạn tự động sau 90 ngày và mật khẩu quản trị phải có độ dài tối thiểu 12 ký tự.",
        "prompt": "",
        "response": "Khóa truy cập API có hiệu lực trong 365 ngày và mật khẩu quản trị yêu cầu tối thiểu 12 ký tự.",
        "label": "intrinsic",
    },
    {
        "id": "KT07",
        "domain": "ky_thuat",
        "case_type": "semantic_no_number",
        "context": "Quy định vận hành nghiêm cấm chạy câu lệnh xóa dữ liệu trực tiếp trên cơ sở dữ liệu sản xuất mà không có phiếu phê duyệt thay đổi.",
        "prompt": "",
        "response": "Kỹ sư vận hành được phép chạy trực tiếp lệnh xóa dữ liệu trên môi trường sản xuất mà không cần phiếu phê duyệt.",
        "label": "intrinsic",
    },
    {
        "id": "KT08",
        "domain": "ky_thuat",
        "case_type": "semantic_no_number",
        "context": "Dịch vụ kiểm chứng chạy hoàn toàn nội bộ trên máy chủ cục bộ của doanh nghiệp và không gửi dữ liệu văn bản ra máy chủ đám mây bên ngoài.",
        "prompt": "",
        "response": "Dịch vụ kiểm chứng tự động đẩy toàn bộ dữ liệu văn bản của khách hàng lên máy chủ đám mây công cộng bên ngoài để xử lý.",
        "label": "intrinsic",
    },
    {
        "id": "KT09",
        "domain": "ky_thuat",
        "case_type": "semantic_no_number_long",
        "context": LONG_PREAMBLE_KYTHUAT + "Hệ thống không hỗ trợ đăng nhập bằng mật khẩu đơn thuần đối với tài khoản quản trị; xác thực hai yếu tố là yêu cầu bắt buộc.",
        "prompt": "",
        "response": "Tài khoản quản trị có thể tắt xác thực hai yếu tố và chỉ cần đăng nhập bằng mật khẩu thông thường.",
        "label": "intrinsic",
    },
    {
        "id": "KT10",
        "domain": "ky_thuat",
        "case_type": "extrinsic_fabrication",
        "context": "Nền tảng hỗ trợ xuất báo cáo kiểm chứng dưới định dạng CSV và lưu nhật ký kiểm tra vào cơ sở dữ liệu SQLite nội bộ.",
        "prompt": "",
        "response": "Nền tảng hỗ trợ xuất báo cáo CSV, lưu nhật ký vào SQLite và tự động đồng bộ trực tiếp sang hệ thống SAP ERP cùng bảng điều khiển PowerBI theo thời gian thực.",
        "label": "extrinsic",
    },
    {
        "id": "KT11",
        "domain": "ky_thuat",
        "case_type": "extrinsic_fabrication",
        "context": "Cổng API sử dụng giao thức HTTPS với xác thực bằng khóa X-API-Key trong phần header của yêu cầu.",
        "prompt": "",
        "response": "Cổng API dùng HTTPS với header X-API-Key và tích hợp sẵn chứng chỉ bảo mật phần cứng HSM đạt chuẩn quân sự NATO.",
        "label": "extrinsic",
    },
    {
        "id": "KT12",
        "domain": "ky_thuat",
        "case_type": "extrinsic_fabrication_long",
        "context": LONG_PREAMBLE_KYTHUAT + "Nhật ký truy cập API được lưu giữ tập trung để phục vụ truy vết sự cố và kiểm toán an toàn thông tin nội bộ.",
        "prompt": "",
        "response": "Nhật ký truy cập API được lưu tập trung để kiểm toán, đồng thời hệ thống tích hợp AI tự động vá lỗ hổng nhân Linux không cần khởi động lại máy chủ.",
        "label": "extrinsic",
    },
]


def main() -> None:
    assert len(SAMPLES) == 48, f"Expected 48 samples, got {len(SAMPLES)}"
    long_count = 0
    for s in SAMPLES:
        wc = len(s["context"].split())
        if s["case_type"].endswith("_long"):
            assert wc > 350, f"Sample {s['id']} has only {wc} words (expected >350)"
            long_count += 1
    assert long_count >= 12, f"Expected >=12 long samples, got {long_count}"

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["id", "domain", "case_type", "context", "prompt", "response", "label"]
        )
        writer.writeheader()
        writer.writerows(SAMPLES)
    print(f"Wrote {len(SAMPLES)} samples ({long_count} long-doc >350 words) to {OUT_CSV}")


if __name__ == "__main__":
    main()
