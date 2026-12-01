# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Vương Xuân Dương · **MSSV:** 2A202603703 · **Provider / model:** `LLM_PROVIDER=claude-cli`, `MODEL_STRONG=claude-sonnet-5-5`, `MODEL_FAST=claude-haiku-5-5`

## 0. Đọc repo (mục 0.1)

1. **Benchmark công bằng vì** mọi hệ thống đều gọi cùng một `llm.chat()` với cùng model, `max_tokens`, `ANSWER_SYSTEM`; chỉ phần context thay đổi, nên chênh lệch điểm đến từ retrieval/knowledge structure. Chi phí judge bị loại bằng `llm.reset_usage()` sau khi hệ thống chạy xong. Token của các thread song song được mỗi worker cộng vào `Usage` riêng, rồi `llm.imap` merge vào counter của thread cha dưới `_lock` — nhờ vậy tổng token của cả lần index/benchmark không bị mất.
2. **Metadata một trang** (`data/raw/*.md`): `url`, `title`, `section`, `prev`, `next`, `links`, `symbols`, `markdown`. `prev/next` thành cạnh `NEXT` (Part 5) và được `follow_links` dùng; `links` thành `LINKS_TO` và cũng là nguồn của `follow_links`; `symbols` thành `MENTIONS`/`MEMBER_OF` và là seed cho GraphRAG.
3. **Các loại câu hỏi:** `single_hop` (13), `multi_hop` (4), `cross_component` (3), `aggregation` (2), `conflict` (1), `unanswerable` (2). Mình đoán flat RAG sẽ thua ở `conflict` (q11) và `multi_hop` (q18) vì câu trả lời nằm rải ở nhiều trang; kết quả đúng như dự đoán, nhưng flat vẫn rất mạnh ở `single_hop`.

## 1. Khám phá corpus

| Section | Số trang | | Section | Số trang |
|---|---|---|---|---|
| timeline-js | 24 | | basics | 8 |
| timeline-react | 21 | | best-practices | 7 |
| examples | 13 | | integrations | 6 |
| features | 12 | | about | 5 |
| installing | 10 | | graph-nexus / site | 3 / 1 |

Trang dài nhất `graph-nexus-timeline-js-api` (41.246 ký tự); ngắn nhất `examples-teammessages` (105 ký tự). **16 cặp gần trùng**, toàn bộ là `timeline-react-*` ↔ `timeline-js-*` (Jaccard shingle 5 từ ≥ 0,5). Top symbol: `Chart.load` (12 trang), `Chart.layout` (10), `Chart.foreground` (8), `Chart.options`, `Chart.merge`, `Graph.neighbours`, `Chart.expand`, `Chart.setProperties` (6).

**Nhận xét:** 45/110 trang là tài liệu Timeline bị nhân đôi giữa bản JS và React, nên một nửa corpus gần như trùng lặp và dễ làm nhiễu top-k. Thông tin còn bị xé giữa nhiều trang: cùng một claim về PDF export nằm ở 3 trang khác section (`features-pdf-export`, `about-security`, `integrations-third-party-libraries`) và chúng mâu thuẫn nhau. Đây chính là kiểu corpus mà chunk-level retrieval khó: trùng lặp, phân tán, mâu thuẫn.

## 2. Chunking, BM25, flat RAG

`fixed` tạo 499 chunk (median 1.200 ký tự), `heading` tạo 808 chunk (median 386, max 3.578). Gold-page recall@6 trên 23 câu có đáp án: **fixed 0,920 vs heading 0,935**.

| Câu | Gold page | `fixed` top-6 | `heading` top-6 |
|---|---|---|---|
| q01 | integrations-webgl | 1,0 | 1,0 |
| q09 | basics-map-mode, basics-combos | 0,5 | 0,5 |
| q10 | features-3d-view, basics-map-mode | 0,5 | 0,5 |
| q11 | features-pdf-export, about-security, integrations-third-party-libraries | **0,67** | **1,0** |
| q18 | about-deprecation-process, installing-upgrading | 0,5 | 0,5 |
| q23 | about-performance, basics-combos, basics-layout-basics | 1,0 | 1,0 |

Khác biệt đáng kể duy nhất là q11: `fixed` cắt paragraph "None. The PDF writer is built into Nexus…" vào giữa một cửa sổ 1.200 ký tự đầy code nên BM25 xếp nó ngoài top-6; `heading` giữ nguyên section "PDF Export > Dependencies" và đưa đúng trang vào top-6. Breadcrumb giúp BM25 vì các từ khoá của tiêu đề/section được lặp lại trong mọi chunk, tăng `tf` cho đúng chủ đề mà không cần embedding. `tokenize()` tách `camelCase` và `dotted.names` (`setMapMode` → `set`, `map`, `mode`, `setmapmode`), nhờ đó câu hỏi tự nhiên khớp được tên API trong tài liệu.

## 3. Agentic loop

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| q01 (dừng ngay) | 1 | `answer()` | judge thấy đủ ngay sau search đầu |
| q09 | 1 | `answer()` | đủ; không cần `follow_links` |
| q24 (unanswerable) | 3 | `search` → `search` → `search` | search thứ 3 không thêm gì mới (kẹt), `sufficient=False` → abstain |
| q25 (unanswerable) | 4 | `search` × 4 | hết `max_steps`, `sufficient=False` → abstain |

Trong cả 25 câu, judge **không chọn `follow_links` hay `open_page` lần nào**; nó luôn chọn `search` khi thiếu, rồi `answer`. q07 và q13 cần thêm đúng 1 search; q24/q25 là các câu duy nhất đi nhiều bước. So với flat: **2,3 vs 1,0 lời gọi LLM**, 2.229/175 vs 1.117/138 token, latency 8,57s vs 4,78s. Accuracy 96% vs 94% (+2 điểm %, khoảng tin cậy chứa 0). Đáng chú ý là cost/câu của agentic lại **thấp hơn** flat (0,0032 vs 0,0036 USD) vì phần lớn token phụ nằm ở judge tier `fast` (0,10/0,50 USD mỗi 1M token), không phải generator `strong`.

## 4. Compiled wiki

Wiki tìm ra **32 dòng `CONFLICT:`** trên 22 trang chủ đề, tiêu biểu là mâu thuẫn PDF:

> `CONFLICT: PDF export requires no dependency because the PDF writer is built into Nexus [graph-nexus-features-pdf-export] vs PDF export uses PDFKit and can also use SVG-to-PDFKit [graph-nexus-integrations-third-party-libraries]. A third page says Nexus includes extra dependencies for map mode and PDF export [graph-nexus-installing-using-graph-nexus-with-plain-javascript].`

Kiểm tra lại trên trang gốc: `graph-nexus-features-pdf-export` viết *"None. The PDF writer is built into Nexus, so there is nothing extra to install, import or load with a script tag."*; `graph-nexus-about-security` viết *"Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins."*; `graph-nexus-integrations-third-party-libraries` viết *"PDF export uses PDFKit and can also use SVG-to-PDFKit."* → mâu thuẫn có thật, wiki không bịa.

**Chi phí index wiki:** 132 lời gọi, 221.776 token vào / 87.470 token ra, 1.020s LLM, **0,7197 USD**. Dedup map đúng 16 trang `timeline-react-*` về bản `timeline-js-*` tương ứng.

## 5. Knowledge graph

| Loại node | Số lượng | | Quan hệ | Số lượng | Lớp |
|---|---|---|---|---|---|
| Symbol | 266 | | MENTIONED_IN | 1.269 | derived |
| Feature | 192 | | RELATED | 750 | derived |
| Option | 156 | | MENTIONS | 434 | deterministic |
| Page | 110 | | MEMBER_OF | 434 | deterministic |
| Value | 107 | | LINKS_TO | 347 | deterministic |
| Component | 72 | | CONFIGURED_BY | 269 | llm |
| Method | 65 | | REQUIRES | 220 | llm |
| Library | 61 | | PART_OF | 168 | llm |
| Mode / Event | 43 / 24 | | IN_SECTION / NEXT | 110 / 95 | deterministic |
| Object / Section | 12 / 11 | | DEFAULT_IS / ALTERNATIVE_TO ... | 92 / 75 ... | llm |

Tổng: **1.119 node / 4.367 cạnh**; deterministic 1.420 cạnh, llm 928, derived 2.019. Bộ lọc triple: **928/928 triple được nhận, 0% sai ontology, 0% sai evidence**, 3 triple có type lạ được hạ về `Feature`. Tuy nhiên chỉ **908/928 (97,8%) evidence là trích nguyên văn**; 20 triple còn lại lọt qua nhờ luật "≥70% từ trùng" — đây là lỗ hổng thật của `evidence_ok`.

- 3 triple hữu ích nhất: `map mode -[INCOMPATIBLE_WITH]-> 3D view` ("Map mode is always 2D: `view3d` is ignored while a map is shown"), `combo().open -[INCOMPATIBLE_WITH]-> map mode`, và `PDF export -[REQUIRES]-> PDFKit` (phía security của mâu thuẫn q11).
- 1 triple sai lọt lưới: `Nexus -[IGNORES]-> third party libraries`, evidence *"Nexus doesn't extend any base JavaScript prototypes, define global variables, or depend on any third party libraries."* Quote là thật nên qua `evidence_ok`, nhưng `IGNORES` ("không tính đến") sai nghĩa — phải là "không phụ thuộc". Bộ lọc chỉ kiểm evidence, không kiểm quan hệ có đúng ngữ nghĩa.

## 6. GraphRAG

Với q11, seed = `ent:pdf export`, `ent:export`, `ent:nexus` + 3 trang BM25; subgraph 2 hop có **229 node / 499 cạnh**. Các trang lọt vào passage: `features-pdf-export`, `timeline-react-export`, `graph-nexus`, `basics-architecture`, `basics-map-mode`, `integrations-third-party-libraries`; facts còn trích thêm `about-security`. So với top-6 của flat: flat có `about-security` và `features-pdf-export` nhưng **không có `basics-map-mode`**, còn graph có `features-pdf-export` nhưng **không có passage `about-security`**. Điểm mấu chốt: graph đặt hai cạnh `PDF export -[REQUIRES]-> PDFKit` và các fact "no dependency" cạnh nhau trong context, nên generator thấy mâu thuẫn; flat tuy recall 1,0 nhưng context bị chia theo chunk nên vẫn trả lời một phía (0,5).

Bỏ hub cut-off (`HUB_DEGREE` → vô cực): subgraph tăng từ 229 lên **416 node / 1.150 cạnh** (+187 node, +651 cạnh) nhưng context vẫn **đúng 9.825 ký tự** và cùng 6 passage, vì `MAX_FACTS=40` và `MAX_PAGES=6` đã chặn. Trên q11, hub cut-off chỉ tiết kiệm công duyệt, không đổi câu trả lời; nó là bảo hiểm rẻ cho các hub kiểu `obj:chart`/`page:site`.

## 7. Benchmark

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 12% | 0% | 7,13 | 1,0 | 47 / 218 | 0,0023 | 0 |
| flat | 94% | 93% | 4,78 | 1,0 | 1.117 / 138 | 0,0036 | 0 |
| agentic | 96% | 92% | 8,57 | 2,3 | 2.229 / 175 | 0,0032 | 0 |
| wiki | 84% | 96% | 5,06 | 1,0 | 2.308 / 130 | 0,0059 | 0 |
| graph | 84% | 80% | 5,05 | 1,0 | 2.661 / 124 | 0,0066 | 0 |
| hybrid | 96% | 98% | 5,25 | 1,0 | 2.879 / 148 | 0,0072 | 0 |

1. **Theo loại câu:** `single_hop` — flat/agentic/hybrid 100%, graph 92%, wiki 81% (wiki sai hẳn q04: nói sai lens/grid). `multi_hop` — wiki 100%, flat/agentic/hybrid 88%, graph 62% (graph bỏ q18: abstain dù tài liệu có). `cross_component` — flat/agentic/hybrid 100%, graph 67% (q14 = 0), wiki 50% (q09 = 0). `conflict` — wiki/graph/hybrid 100%, flat/agentic 50%. `aggregation` — agentic/wiki 100%, flat/graph/hybrid 75% (q07 = 0,5 vì thiếu betweenness). `unanswerable` — mọi hệ thống có retrieval 100%.
2. **Recall không giải thích trọn accuracy** (Pearson r = 0,83 trên 138 dòng có gold). Recall cao vẫn sai: flat q11 recall 1,0 nhưng 0,5 (không nêu mâu thuẫn); wiki q04 recall 1,0 nhưng 0,0 (đảo lens/grid). Ngược lại, recall thấp vẫn đúng: flat/agentic q09 và q10 recall 0,5 nhưng điểm 1,0 vì một trang đã chứa đủ cả hai phần.
3. **Điểm hoà vốn:** so với flat, wiki đắt hơn 0,0023 USD/câu và graph đắt hơn 0,0030 USD/câu, nên **không bao giờ hoà vốn bằng tiết kiệm token** (index 0,7197 / 0,7514 USD chỉ là chi phí cộng thêm). Agentic không có index và rẻ hơn flat 0,0004 USD/câu nên hoà vốn ngay. Wiki/graph chỉ đáng khi giá trị nằm ở accuracy trên `conflict`/`multi_hop`, không phải ở hóa đơn token.
4. **Kiểm tra tay 5 câu** (q01, q09, q11, q18, q24): mình đồng ý với judge **5/5**. Ví dụ q11 flat bị 0,5 là đúng vì câu trả lời chọn phe "PDFKit" mà không nêu mâu thuẫn; q24 cả 6 hệ thống đều abstain nên 1,0 là đúng. Rủi ro thiên lệch: judge cùng model với generator (Sonnet 5.5) nên có thể tự ưu tiên câu trả lời giống mình, ưu tiên câu dài/nhiều bullet, và bỏ qua lỗi tinh vi; 25 câu cũng quá ít để phát hiện thiên lệch hệ thống.
5. **Ý nghĩa thống kê (bootstrap 1.000 lần, 25 câu):** hybrid−flat +2 điểm %, CI95 [0; +6]; agentic−flat +2, [0; +6]; graph−flat −10, [−22; 0]; wiki−flat −10, [−24; +4]; graph−hybrid −12, [−22; −4]. Vậy với 25 câu, chênh lệch phải cỡ **>6 điểm %** mới tách được khỏi nhiễu; chỉ graph vs hybrid là khác biệt có ý nghĩa, còn mọi so sánh với flat đều chưa đủ bằng chứng.

**Giới hạn:** 25 câu, một lần chạy, cache replay latency; `claude-cli` chỉ cho token xấp xỉ (~4 ký tự/token) và giá trong `.env` là placeholder (2/10 và 0,10/0,50 USD mỗi 1M token), nên cột cost chỉ để so sánh tương đối. Judge cùng họ model với generator, chấm 0/0,5/1.

## 8. Khuyến nghị

Với một bộ tài liệu SDK thật của công ty, mình sẽ mặc định **flat RAG trên `heading_chunks` + BM25** vì nó đạt 94% với 1 lời gọi/câu và không có chi phí index; breadcrumb gần như miễn phí mà lại cứu đúng câu conflict. Mình chỉ thêm **GraphRAG/hybrid** khi corpus có nhiều câu hỏi kiểu đối chiếu, phụ thuộc chéo giữa tính năng và mâu thuẫn giữa các trang — đó là nơi graph/hybrid lấy lại 50 điểm % trên q11 và giữ 100% ở `conflict`. **Agentic** là lựa chọn tốt thứ hai: accuracy cao nhất cùng hybrid nhưng đắt hơn về latency (8,6s) và số lời gọi, đổi lại không cần index. Wiki chỉ nên biên dịch một lần cho các chủ đề ổn định, ít thay đổi, và phải chấp nhận nó yếu ở `single_hop` (81%) — mình sẽ không dùng wiki làm hệ thống duy nhất. Cuối cùng, trước khi đầu tư graph, hãy tăng `k`/chỉnh BM25 và đo lại: khoảng cách 2 điểm % giữa flat và hybrid nằm trong khoảng tin cậy, chưa đủ để biện minh cho 0,75 USD index.
