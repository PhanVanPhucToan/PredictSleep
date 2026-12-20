import os
import sys
import joblib
import pandas as pd
import pygame

# ==========================================
# 1. KHỞI TẠO PYGAME (MÀN HÌNH NHỎ GỌN)
# ==========================================
pygame.init()

WIDTH = 820
HEIGHT = 650

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("DỰ ĐOÁN THIẾU NGỦ")
clock = pygame.time.Clock()

# ==========================================
# 2. MÀU SẮC VÀ FONT CHỮ
# ==========================================
BG = (24, 24, 27)  # Xám than tối
PANEL = (39, 39, 42)  # Khung xám nhẹ
INPUT_BG = (52, 52, 58)  # Nền ô nhập
ACTIVE_BG = (30, 58, 95)  # Nền khi đang chọn
BORDER = (82, 82, 91)  # Viền mờ

WHITE = (244, 244, 245)
GRAY = (161, 161, 170)
ACCENT = (13, 148, 136)  # Xanh ngọc (Teal) - Nút DỰ ĐOÁN
ACCENT_HOVER = (20, 184, 166)
COLOR_RESET = (100, 116, 139)  # Xám xanh - Nút LÀM MỚI
RED = (248, 113, 113)
YELLOW = (251, 191, 36)
GREEN = (52, 211, 153)

font = pygame.font.SysFont("segoeui", 16)
small_font = pygame.font.SysFont("segoeui", 14)
title_font = pygame.font.SysFont("segoeui", 26, bold=True)
result_font = pygame.font.SysFont("segoeui", 19, bold=True)

# ==========================================
# 3. ĐƯỜNG DẪN FILE MÔ HÌNH
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best_sleep_model.pkl")

model = None
model_error = ""

try:
  if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Không tìm thấy file best_sleep_model.pkl")
  model = joblib.load(MODEL_PATH)
  print("Tải mô hình thành công!")
except Exception as e:
  model_error = str(e)
  print("LỖI TẢI MÔ HÌNH:", model_error)

# ==========================================
# 4. CÁC THUỘC TÍNH ĐẦU VÀO (HIỂN THỊ TIẾNG VIỆT, GỬI GIÁ TRỊ GỐC)
# ==========================================
fields = [
    {"label": "Tuổi", "key": "age", "type": "int", "default": "21"},
    {
        "label": "Giới tính",
        "key": "gender",
        "type": "choice",
        "options": ["Nam", "Nữ", "Khác (Non-Binary)"],
        "values": ["Male", "Female", "Non-Binary"],
    },
    {
        "label": "Nghề nghiệp",
        "key": "occupation_type",
        "type": "choice",
        "options": [
            "Học sinh / Sinh viên",
            "Nhân viên văn phòng (9h-17h)",
            "Làm việc từ xa (Công nghệ)",
            "Y tế / Làm theo ca",
            "Làm việc tự do (Freelancer)",
        ],
        "values": [
            "Student",
            "Corporate 9-to-5",
            "Remote Tech",
            "Healthcare / Shift Worker",
            "Freelancer",
        ],
    },
    {
        "label": "Đồng hồ sinh học",
        "key": "chronotype",
        "type": "choice",
        "options": [
            "Người dậy sớm",
            "Bình thường / Trung gian",
            "Cú đêm (Thức khuya)",
        ],
        "values": ["Morning Lark", "Intermediate", "Night Owl"],
    },
    {
        "label": "Dùng điện thoại trước khi ngủ (phút)",
        "key": "bedtime_phone_minutes",
        "type": "float",
        "default": "60",
    },
    {
        "label": "Ứng dụng trước khi ngủ",
        "key": "primary_bedtime_app",
        "type": "choice",
        "options": [
            "TikTok / Reels",
            "YouTube",
            "Instagram / Reddit",
            "Chơi game",
            "Đọc sách / E-book",
            "Nhắn tin / Trò chuyện",
        ],
        "values": [
            "TikTok / Reels",
            "YouTube",
            "Instagram / Reddit",
            "Gaming",
            "Reading / E-book",
            "Messaging / Chat",
        ],
    },
    {
        "label": "Độ sáng màn hình (0 - 100%)",
        "key": "screen_brightness_pct",
        "type": "float",
        "default": "70",
    },
    {
        "label": "Bộ lọc ánh sáng xanh",
        "key": "blue_light_filter_active",
        "type": "choice",
        "options": ["Không bật", "Có bật"],
        "values": [0, 1],
    },
    {
        "label": "Lượng caffeine sau 17h (mg)",
        "key": "caffeine_post_5pm_mg",
        "type": "float",
        "default": "50",
    },
    {
        "label": "Thời gian vận động (phút)",
        "key": "physical_activity_min",
        "type": "float",
        "default": "30",
    },
]

# Lưu giá trị đang nhập (cho ô số) hoặc chỉ số lựa chọn (cho ô chọn)
inputs = [0 if f["type"] == "choice" else "" for f in fields]
active_input = -1
result = ""
error = ""

# ==========================================
# 5. TỌA ĐỘ VÀ HÀM VẼ GIAO DIỆN
# ==========================================
PANEL_X, PANEL_Y, PANEL_W, PANEL_H = 30, 82, 760, 415
INPUT_X, INPUT_W, INPUT_H = 380, 380, 32
ROW_START_Y = 98
ROW_GAP = 39

BTN_PREDICT = pygame.Rect(215, 512, 180, 42)
BTN_RESET = pygame.Rect(425, 512, 180, 42)


def draw_text(text, x, y, color=WHITE, f=font):
  image = f.render(str(text), True, color)
  screen.blit(image, (x, y))


def draw_button(rect, text, color):
  pygame.draw.rect(screen, color, rect, border_radius=8)
  image = font.render(text, True, WHITE)
  screen.blit(
      image,
      (
          rect.centerx - image.get_width() // 2,
          rect.centery - image.get_height() // 2,
      ),
  )


def draw_interface():
  screen.fill(BG)

  # Tiêu đề
  title_img = title_font.render("DỰ ĐOÁN MỨC ĐỘ THIẾU NGỦ", True, ACCENT_HOVER)
  screen.blit(title_img, (WIDTH // 2 - title_img.get_width() // 2, 16))

  sub_img = small_font.render(
      "Ứng dụng Machine Learning dự đoán tình trạng nợ ngủ", True, GRAY
  )
  screen.blit(sub_img, (WIDTH // 2 - sub_img.get_width() // 2, 50))

  # Khung nhập liệu
  pygame.draw.rect(
      screen, PANEL, (PANEL_X, PANEL_Y, PANEL_W, PANEL_H), border_radius=12
  )

  for i, field in enumerate(fields):
    y = ROW_START_Y + i * ROW_GAP

    # Nhãn tên trường
    draw_text(field["label"], PANEL_X + 20, y + 6, WHITE, small_font)

    if field["type"] == "choice":
      # Vẽ 2 nút mũi tên < và > để chọn giá trị có sẵn
      left_btn = pygame.Rect(INPUT_X, y, 36, INPUT_H)
      right_btn = pygame.Rect(INPUT_X + INPUT_W - 36, y, 36, INPUT_H)
      mid_rect = pygame.Rect(INPUT_X + 42, y, INPUT_W - 84, INPUT_H)

      pygame.draw.rect(screen, ACCENT, left_btn, border_radius=6)
      pygame.draw.rect(screen, ACCENT, right_btn, border_radius=6)
      pygame.draw.rect(screen, INPUT_BG, mid_rect, border_radius=6)
      pygame.draw.rect(screen, BORDER, mid_rect, 1, border_radius=6)

      l_txt = font.render("<", True, WHITE)
      r_txt = font.render(">", True, WHITE)
      screen.blit(
          l_txt,
          (
              left_btn.centerx - l_txt.get_width() // 2,
              left_btn.centery - l_txt.get_height() // 2,
          ),
      )
      screen.blit(
          r_txt,
          (
              right_btn.centerx - r_txt.get_width() // 2,
              right_btn.centery - r_txt.get_height() // 2,
          ),
      )

      cur_label = field["options"][inputs[i]]
      c_txt = small_font.render(cur_label, True, WHITE)
      screen.blit(
          c_txt,
          (
              mid_rect.centerx - c_txt.get_width() // 2,
              mid_rect.centery - c_txt.get_height() // 2,
          ),
      )
    else:
      # Ô nhập số
      input_rect = pygame.Rect(INPUT_X, y, INPUT_W, INPUT_H)
      bg_color = ACTIVE_BG if active_input == i else INPUT_BG
      border_color = ACCENT_HOVER if active_input == i else BORDER

      pygame.draw.rect(screen, bg_color, input_rect, border_radius=6)
      pygame.draw.rect(screen, border_color, input_rect, 1, border_radius=6)

      val = inputs[i]
      if val == "":
        draw_text(
            f"VD: {field.get('default', '')}",
            INPUT_X + 12,
            y + 6,
            GRAY,
            small_font,
        )
      else:
        draw_text(val, INPUT_X + 12, y + 6, WHITE, small_font)

  # Nút bấm
  draw_button(BTN_PREDICT, "DỰ ĐOÁN", ACCENT)
  draw_button(BTN_RESET, "LÀM MỚI", COLOR_RESET)

  # Khung kết quả
  res_rect = pygame.Rect(30, 568, 760, 68)
  pygame.draw.rect(screen, PANEL, res_rect, border_radius=10)
  pygame.draw.rect(screen, BORDER, res_rect, 1, border_radius=10)

  if model_error:
    draw_text("LỖI MÔ HÌNH: Không tải được mô hình!", 50, 579, RED, small_font)
    draw_text(model_error[:80], 50, 603, YELLOW, small_font)
  elif error:
    draw_text("THÔNG BÁO: " + error, 50, 591, RED, small_font)
  elif result:
    draw_text("KẾT QUẢ DỰ ĐOÁN:", 50, 579, GRAY, small_font)
    draw_text(result, 50, 600, GREEN, result_font)
  else:
    draw_text(
        "Chọn/nhập thông tin rồi bấm DỰ ĐOÁN để xem kết quả.", 50, 591, GRAY
    )

  pygame.display.flip()


# ==========================================
# 6. HÀM KIỂM TRA DỮ LIỆU
# ==========================================
def validate_data():
  data = {}
  for i, field in enumerate(fields):
    key = field["key"]
    data_type = field["type"]

    if data_type == "choice":
      idx = inputs[i]
      data[key] = field["values"][idx]
    else:
      value = inputs[i].strip()
      if value == "":
        raise ValueError(f"Vui lòng nhập: {field['label']}!")
      try:
        data[key] = int(value) if data_type == "int" else float(value)
      except ValueError:
        raise ValueError(f"Chỉ được nhập số tại: {field['label']}!")

  if data["age"] <= 0:
    raise ValueError("Tuổi phải lớn hơn 0!")
  if data["bedtime_phone_minutes"] < 0:
    raise ValueError("Thời gian dùng điện thoại phải lớn hơn hoặc bằng 0!")
  if not 0 <= data["screen_brightness_pct"] <= 100:
    raise ValueError("Độ sáng màn hình phải từ 0 đến 100!")
  if data["caffeine_post_5pm_mg"] < 0:
    raise ValueError("Lượng caffeine phải lớn hơn hoặc bằng 0!")
  if data["physical_activity_min"] < 0:
    raise ValueError("Thời gian vận động phải lớn hơn hoặc bằng 0!")

  return data


# ==========================================
# 7. HÀM DỰ ĐOÁN
# ==========================================
def predict():
  global result, error
  result = ""
  error = ""

  try:
    if model is None:
      raise RuntimeError("Mô hình chưa được tải. Kiểm tra lại file .pkl.")

    data = validate_data()
    features = [f["key"] for f in fields]
    df = pd.DataFrame([data], columns=features)

    prediction = model.predict(df)[0]

    labels = {
        "Optimal Recovery": "Phục hồi tối ưu",
        "Mild Deficit": "Thiếu hụt nhẹ",
        "Moderate Debt": "Nợ ngủ trung bình",
        "Severe Sleep Debt": "Nợ ngủ nghiêm trọng",
    }
    result = labels.get(prediction, str(prediction))
  except Exception as e:
    error = str(e)


# ==========================================
# 8. HÀM LÀM MỚI
# ==========================================
def reset():
  global inputs, result, error, active_input
  inputs = [0 if f["type"] == "choice" else "" for f in fields]
  result = ""
  error = ""
  active_input = -1


# ==========================================
# 9. HÀM CHÍNH
# ==========================================
def main():
  global active_input, result, error
  running = True
  pygame.key.start_text_input()

  while running:
    for event in pygame.event.get():
      if event.type == pygame.QUIT:
        running = False

      elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
        mouse = event.pos
        active_input = -1

        for i, field in enumerate(fields):
          y = ROW_START_Y + i * ROW_GAP

          if field["type"] == "choice":
            left_btn = pygame.Rect(INPUT_X, y, 36, INPUT_H)
            right_btn = pygame.Rect(INPUT_X + INPUT_W - 36, y, 36, INPUT_H)
            n = len(field["options"])

            if left_btn.collidepoint(mouse):
              inputs[i] = (inputs[i] - 1) % n
              result = ""
              error = ""
            elif right_btn.collidepoint(mouse):
              inputs[i] = (inputs[i] + 1) % n
              result = ""
              error = ""
          else:
            rect = pygame.Rect(INPUT_X, y, INPUT_W, INPUT_H)
            if rect.collidepoint(mouse):
              active_input = i

        if BTN_PREDICT.collidepoint(mouse):
          predict()
        elif BTN_RESET.collidepoint(mouse):
          reset()

      elif event.type == pygame.TEXTINPUT:
        if active_input != -1 and fields[active_input]["type"] != "choice":
          inputs[active_input] += event.text
          result = ""
          error = ""

      elif event.type == pygame.KEYDOWN:
        if active_input != -1:
          if event.key == pygame.K_BACKSPACE:
            inputs[active_input] = inputs[active_input][:-1]
          elif event.key == pygame.K_RETURN:
            next_idx = active_input + 1
            while next_idx < len(fields) and fields[next_idx]["type"] == "choice":
              next_idx += 1
            active_input = next_idx if next_idx < len(fields) else -1
          elif event.key == pygame.K_ESCAPE:
            active_input = -1
          result = ""
          error = ""
        elif event.key == pygame.K_ESCAPE:
          running = False

    draw_interface()
    clock.tick(60)

  pygame.key.stop_text_input()
  pygame.quit()
  sys.exit()


if __name__ == "__main__":
  main()