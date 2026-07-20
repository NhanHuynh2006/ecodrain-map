/* EcoDrain Map - hàm dùng chung cho frontend
   KHÔNG dùng localStorage/sessionStorage: vai trò lấy từ URL param hoặc biến JS. */

// ---- 1. Địa chỉ backend API ----
// Nếu web được backend phục vụ (mở qua http://localhost:8000) -> dùng cùng origin.
// Nếu mở bằng file:// hoặc cần chỉ định riêng -> dùng ?api=... hoặc mặc định localhost:8000.
function getApiBase() {
  const p = new URLSearchParams(location.search);
  if (p.get("api")) return p.get("api").replace(/\/$/, "");
  if (location.protocol === "file:") return "http://localhost:8000";
  return location.origin;
}
const API = getApiBase();

// ---- 2. Vai trò người dùng (citizen / manager) ----
// Lấy từ URL param ?role=... ; nếu không có sẽ do trang tự hỏi và lưu vào biến này.
let CURRENT_ROLE = new URLSearchParams(location.search).get("role") || null;
function setRole(r) { CURRENT_ROLE = r; }
function getRole() { return CURRENT_ROLE || "citizen"; }
function isManager() { return getRole() === "manager"; }

// ---- 3. Nhãn tiếng Việt cho 3 mức tắc ----
const CLOG_LABEL = {
  clear:   { text: "🟢 Không tắc",  cls: "clear" },
  partial: { text: "🟡 Tắc nhẹ",    cls: "partial" },
  blocked: { text: "🔴 Tắc nặng",   cls: "blocked" },
};

// ---- 4. Gọi API có xử lý lỗi thân thiện ----
async function apiGet(path) {
  const res = await fetch(API + path);
  if (!res.ok) throw new Error("Lỗi máy chủ: " + res.status);
  return res.json();
}
async function apiSend(path, method, body) {
  const res = await fetch(API + path, {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || ("Lỗi máy chủ: " + res.status));
  return data;
}

// ---- 5. Đọc file ảnh -> base64 ----
function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error("Không đọc được ảnh, thử chụp lại."));
    reader.readAsDataURL(file);
  });
}
