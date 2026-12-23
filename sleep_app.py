
import math
import os
import sys

import joblib
import pandas as pd
import pygame

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best_sleep_model.pkl")


# Cấu hình model (khớp với train_model.ipynb)

FEATURES = [
    "age", "gender", "occupation_type", "chronotype",
    "bedtime_phone_minutes", "primary_bedtime_app", "screen_brightness_pct",
    "blue_light_filter_active", "caffeine_post_5pm_mg", "physical_activity_min",
]

GENDERS = [("Female", "Nữ"), ("Male", "Nam"), ("Non-Binary", "Khác")]
OCCUPATIONS = [
    ("Corporate 9-to-5", "Văn phòng 9-5"),
    ("Freelance / Creative", "Freelance / Sáng tạo"),
    ("Healthcare / Shift Worker", "Y tế / Làm ca"),
    ("Remote Tech", "Lập trình từ xa"),
    ("Student", "Sinh viên"),
]
CHRONOTYPES = [
    ("Morning Lark", "Người hướng sáng"),
    ("Intermediate", "Người trung gian"),
    ("Night Owl", "Người hướng đêm"),
]
APPS = [
    ("Instagram / Reddit", "Instagram / Reddit"),
    ("Messaging / Chat", "Nhắn tin / Chat"),
    ("News / Reading", "Tin tức / Đọc báo"),
    ("Streaming (Netflix/Hulu)", "Streaming (Netflix/Hulu)"),
    ("TikTok / Reels", "TikTok / Reels"),
    ("YouTube", "YouTube"),
]

CLASS_ORDER = ["Optimal Recovery", "Mild Deficit", "Moderate Debt", "Severe Sleep Debt"]
CLASS_VI = {
    "Optimal Recovery": "Phục hồi giấc ngủ tốt",
    "Mild Deficit": "Thiếu ngủ nhẹ",
    "Moderate Debt": "Thiếu ngủ mức trung bình",
    "Severe Sleep Debt": "Thiếu ngủ nghiêm trọng",
}
CLASS_COLOR = {
    "Optimal Recovery": (80, 200, 140),
    "Mild Deficit": (235, 200, 80),
    "Moderate Debt": (240, 150, 70),
    "Severe Sleep Debt": (235, 90, 100),
}
ADVICE = {
    "Optimal Recovery": "Giấc ngủ của bạn đang khá tốt. Hãy duy trì giờ đi ngủ và thức dậy đều đặn, đồng thời tiếp tục giữ những thói quen sinh hoạt lành mạnh.",
    "Mild Deficit": "Bạn đang thiếu ngủ nhẹ. Hãy thử đi ngủ sớm hơn một chút, hạn chế sử dụng điện thoại trước khi ngủ và tránh uống cà phê vào buổi chiều tối.",
    "Moderate Debt": "Bạn đang thiếu ngủ ở mức trung bình. Hãy ưu tiên ngủ đủ thời gian cần thiết, duy trì lịch ngủ cố định và hạn chế các hoạt động gây mất tập trung trước giờ đi ngủ.",
    "Severe Sleep Debt": "Bạn đang thiếu ngủ nghiêm trọng. Hãy ưu tiên cải thiện giấc ngủ, dành đủ thời gian nghỉ ngơi và điều chỉnh lịch sinh hoạt. Nếu tình trạng kéo dài hoặc ảnh hưởng đến sức khỏe, hãy cân nhắc gặp bác sĩ để được tư vấn.",
}

DEFAULTS = {
    "age": 34, "gender": "Female", "occupation_type": "Corporate 9-to-5",
    "chronotype": "Intermediate", "bedtime_phone_minutes": 60,
    "primary_bedtime_app": "YouTube", "screen_brightness_pct": 55,
    "blue_light_filter_active": 0, "caffeine_post_5pm_mg": 30,
    "physical_activity_min": 35,
}


# Giao diện

W, H = 1280, 780
BG = (14, 18, 38)
CARD = (25, 32, 62)
CARD_EDGE = (44, 54, 96)
TEXT = (232, 236, 252)
MUTED = (140, 150, 188)
ACCENT = (122, 132, 255)
TRACK = (46, 56, 100)

_font_cache = {}


def get_font(size, bold=False):
    key = (size, bold)
    if key in _font_cache:
        return _font_cache[key]
    names = ["segoeui", "arial", "tahoma", "helveticaneue", "helvetica",
             "dejavusans", "notosans", "liberationsans", "ubuntu", "freesans"]
    font = None
    for n in names:
        path = pygame.font.match_font(n, bold=bold)
        if path:
            font = pygame.font.Font(path, size)
            break
    if font is None:
        font = pygame.font.Font(None, size + 6)
    _font_cache[key] = font
    return font


def draw_text(surf, s, font, color, pos, anchor="topleft"):
    img = font.render(s, True, color)
    r = img.get_rect(**{anchor: pos})
    surf.blit(img, r)
    return r


def wrap_text(s, font, max_w):
    words, lines, cur = s.split(), [], ""
    for w in words:
        test = (cur + " " + w).strip()
        if font.size(test)[0] <= max_w:
            cur = test
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def lerp(a, b, t):
    return a + (b - a) * t


def card(surf, rect, title):
    pygame.draw.rect(surf, CARD, rect, border_radius=18)
    pygame.draw.rect(surf, CARD_EDGE, rect, width=1, border_radius=18)
    draw_text(surf, title, get_font(21, True), TEXT, (rect.x + 22, rect.y + 18))


class Slider:
    def __init__(self, key, label, lo, hi, unit, x, y, w):
        self.key, self.label, self.lo, self.hi, self.unit = key, label, lo, hi, unit
        self.x, self.y, self.w = x, y, w
        self.track = pygame.Rect(x, y + 36, w, 8)
        self.dragging = False

    def value_from_x(self, mx):
        t = min(1, max(0, (mx - self.track.x) / self.track.w))
        return int(round(self.lo + t * (self.hi - self.lo)))

    def handle(self, e, state):
        hit = self.track.inflate(0, 30)
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and hit.collidepoint(e.pos):
            self.dragging = True
        if e.type == pygame.MOUSEBUTTONUP and e.button == 1:
            self.dragging = False
        if self.dragging and e.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEMOTION):
            v = self.value_from_x(e.pos[0])
            if v != state[self.key]:
                state[self.key] = v
                return True
        return False

    def draw(self, surf, state):
        v = state[self.key]
        draw_text(surf, self.label, get_font(16), MUTED, (self.x, self.y))
        draw_text(surf, f"{v} {self.unit}".strip(), get_font(17, True), TEXT,
                  (self.x + self.w, self.y), "topright")
        pygame.draw.rect(surf, TRACK, self.track, border_radius=4)
        t = (v - self.lo) / (self.hi - self.lo)
        fill = pygame.Rect(self.track.x, self.track.y, max(8, int(self.w * t)), 8)
        pygame.draw.rect(surf, ACCENT, fill, border_radius=4)
        kx, ky = self.track.x + int(self.w * t), self.track.centery
        pygame.draw.circle(surf, (255, 255, 255), (kx, ky), 11)
        pygame.draw.circle(surf, ACCENT, (kx, ky), 11, 3)


class Chips:
    def __init__(self, key, label, options, x, y, w):
        self.key, self.label, self.options = key, label, options
        self.x, self.y, self.w = x, y, w
        font = get_font(15)
        self.rects = []
        cx, cy = x, y + 28
        for val, text in options:
            cw = font.size(text)[0] + 26
            if cx + cw > x + w:
                cx, cy = x, cy + 42
            self.rects.append((val, text, pygame.Rect(cx, cy, cw, 34)))
            cx += cw + 8
        self.height = cy + 34 - y

    def handle(self, e, state):
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
            for val, _, r in self.rects:
                if r.collidepoint(e.pos) and state[self.key] != val:
                    state[self.key] = val
                    return True
        return False

    def draw(self, surf, state):
        draw_text(surf, self.label, get_font(16), MUTED, (self.x, self.y))
        mouse = pygame.mouse.get_pos()
        for val, text, r in self.rects:
            sel = state[self.key] == val
            col = ACCENT if sel else (TRACK if not r.collidepoint(mouse) else (62, 74, 126))
            pygame.draw.rect(surf, col, r, border_radius=17)
            draw_text(surf, text, get_font(15, sel), (255, 255, 255) if sel else TEXT,
                      r.center, "center")


class Toggle:
    def __init__(self, key, label, x, y):
        self.key, self.label, self.x, self.y = key, label, x, y
        self.rect = pygame.Rect(x, y, 52, 28)

    def handle(self, e, state):
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
            if self.rect.inflate(300, 6).collidepoint(e.pos):
                state[self.key] = 0 if state[self.key] else 1
                return True
        return False

    def draw(self, surf, state):
        on = bool(state[self.key])
        pygame.draw.rect(surf, (80, 200, 140) if on else TRACK, self.rect, border_radius=14)
        kx = self.rect.right - 14 if on else self.rect.x + 14
        pygame.draw.circle(surf, (255, 255, 255), (kx, self.rect.centery), 11)
        draw_text(surf, self.label, get_font(16), TEXT, (self.rect.right + 14, self.rect.centery), "midleft")


class App:
    def __init__(self, model_path=MODEL_PATH):
        self.model_path = model_path
        pygame.init()
        pygame.display.set_caption("Dự đoán nợ ngủ - Sleep Debt Predictor")
        self.screen = pygame.display.set_mode((W, H), pygame.RESIZABLE | pygame.SCALED)
        self.clock = pygame.time.Clock()
        self.state = dict(DEFAULTS)
        self.model, self.error = None, None
        self.probs = {c: 0.0 for c in CLASS_ORDER}
        self.shown = {c: 0.0 for c in CLASS_ORDER}
        self.pred = None
        self.t = 0.0
        self.load_model()
        self.build_widgets()
        self.predict()

    # model
    def load_model(self):
        try:
            self.model = joblib.load(self.model_path)
        except FileNotFoundError:
            self.error = (f"Không tìm thấy file model: {self.model_path}. "
                          "Hãy đặt best_sleep_model.pkl cùng thư mục với sleep_app.py.")
        except Exception as ex:  # noqa: BLE001
            self.error = (f"Không tải được model ({type(ex).__name__}).")

    def predict(self):
        if self.model is None:
            return
        row = {k: self.state[k] for k in FEATURES}
        df = pd.DataFrame([row], columns=FEATURES)
        proba = self.model.predict_proba(df)[0]
        classes = list(self.model.classes_)
        self.probs = {c: float(p) for c, p in zip(classes, proba)}
        self.pred = classes[int(proba.argmax())]

    # widgets 
    def build_widgets(self):
        c1x, c2x = 52, 472
        self.sliders = []
        y = 110 + 62
        for key, label, lo, hi, unit in [
            ("age", "Tuổi", 18, 65, "tuổi"),
            ("bedtime_phone_minutes", "Dùng điện thoại trước khi ngủ", 1, 180, "phút"),
            ("screen_brightness_pct", "Độ sáng màn hình", 10, 100, "%"),
            ("caffeine_post_5pm_mg", "Caffeine sau 17h", 0, 250, "mg"),
            ("physical_activity_min", "Vận động mỗi ngày", 0, 112, "phút"),
        ]:
            self.sliders.append(Slider(key, label, lo, hi, unit, c1x, y, 356))
            y += 78
        self.toggle = Toggle("blue_light_filter_active", "Bật bộ lọc ánh sáng xanh", c1x, y + 6)

        self.chips = []
        y = 110 + 62
        for key, label, opts in [
            ("gender", "Giới tính", GENDERS),
            ("occupation_type", "Nghề nghiệp", OCCUPATIONS),
            ("chronotype", "Nhịp sinh học", CHRONOTYPES),
            ("primary_bedtime_app", "Ứng dụng hay dùng trước khi ngủ", APPS),
        ]:
            ch = Chips(key, label, opts, c2x, y, 356)
            self.chips.append(ch)
            y += ch.height + 26

        self.reset_btn = pygame.Rect(892, 676, 336, 44)

    #events 
    def reset(self):
        self.state = dict(DEFAULTS)
        self.predict()

    def handle(self, e):
        if e.type == pygame.KEYDOWN:
            if e.key == pygame.K_ESCAPE:
                pygame.event.post(pygame.event.Event(pygame.QUIT))
            elif e.key == pygame.K_r:
                self.reset()
            return
        changed = False
        for w in (*self.sliders, self.toggle, *self.chips):
            changed |= w.handle(e, self.state)
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and self.reset_btn.collidepoint(e.pos):
            self.reset()
            return
        if changed:
            self.predict()

    # vẽ 
    def draw_header(self, s):
        # mặt trăng + sao
        pygame.draw.circle(s, (250, 232, 150), (62, 48), 22)
        pygame.draw.circle(s, BG, (72, 42), 19)
        for sx, sy, r in [(98, 28, 2), (112, 58, 2), (92, 66, 1)]:
            pygame.draw.circle(s, (250, 232, 150), (sx, sy), r)
        draw_text(s, "Dự đoán mức độ nợ ngủ", get_font(30, True), TEXT, (132, 20))
        draw_text(s, "Điều chỉnh thói quen bên dưới, kết quả cập nhật ngay lập tức",
                  get_font(16), MUTED, (134, 58))

    def draw_result(self, s):
        r = pygame.Rect(872, 100, 376, 640)
        card(s, r, "Kết quả dự đoán")
        if self.error:
            y = r.y + 70
            for line in wrap_text(self.error, get_font(16), r.w - 44):
                draw_text(s, line, get_font(16), CLASS_COLOR["Severe Sleep Debt"], (r.x + 22, y))
                y += 24
            return

        col = CLASS_COLOR[self.pred]
        pill = pygame.Rect(r.x + 22, r.y + 66, r.w - 44, 84)
        pygame.draw.rect(s, tuple(int(c * 0.22 + 25 * 0.78) for c in col), pill, border_radius=16)
        pygame.draw.rect(s, col, pill, width=2, border_radius=16)
        draw_text(s, CLASS_VI[self.pred], get_font(27, True), col, (pill.centerx, pill.y + 32), "center")
        draw_text(s, f"Độ tin cậy {self.probs[self.pred] * 100:.1f}%", get_font(16),
                  TEXT, (pill.centerx, pill.y + 62), "center")

        y = r.y + 176
        draw_text(s, "Xác suất từng mức", get_font(16), MUTED, (r.x + 22, y))
        y += 32
        for c in CLASS_ORDER:
            self.shown[c] = lerp(self.shown[c], self.probs[c], 0.18)
            draw_text(s, CLASS_VI[c], get_font(15, c == self.pred), TEXT, (r.x + 22, y))
            draw_text(s, f"{self.probs[c] * 100:.1f}%", get_font(15, True), TEXT,
                      (r.right - 22, y), "topright")
            bar = pygame.Rect(r.x + 22, y + 26, r.w - 44, 12)
            pygame.draw.rect(s, TRACK, bar, border_radius=6)
            fw = int(bar.w * self.shown[c])
            if fw > 0:
                pygame.draw.rect(s, CLASS_COLOR[c], (bar.x, bar.y, max(fw, 8), bar.h), border_radius=6)
            y += 58

        y += 6
        pygame.draw.line(s, CARD_EDGE, (r.x + 22, y), (r.right - 22, y))
        y += 14
        draw_text(s, "Gợi ý", get_font(16), MUTED, (r.x + 22, y))
        y += 26
        for line in wrap_text(ADVICE[self.pred], get_font(15), r.w - 44):
            draw_text(s, line, get_font(15), TEXT, (r.x + 22, y))
            y += 22

    def draw(self):
        s = self.screen
        s.fill(BG)
        self.draw_header(s)

        card(s, pygame.Rect(32, 100, 392, 640), "Thói quen hằng ngày")
        for sl in self.sliders:
            sl.draw(s, self.state)
        self.toggle.draw(s, self.state)

        card(s, pygame.Rect(452, 100, 396, 640), "Hồ sơ cá nhân")
        for ch in self.chips:
            ch.draw(s, self.state)

        self.draw_result(s)

        draw_text(s, "Mô hình Logistic Regression, độ chính xác ~73%. Kết quả chỉ mang tính tham khảo, "
                     "không thay thế tư vấn y tế.", get_font(13), MUTED, (W // 2, H - 20), "center")

        hover = self.reset_btn.collidepoint(pygame.mouse.get_pos())
        pygame.draw.rect(s, (62, 74, 126) if hover else TRACK, self.reset_btn, border_radius=22)
        draw_text(s, "Đặt lại mặc định", get_font(16, True), TEXT, self.reset_btn.center, "center")

    def run(self):
        running = True
        while running:
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    running = False
                else:
                    self.handle(e)
            self.draw()
            pygame.display.flip()
            self.clock.tick(60)
        pygame.quit()


def main():
    model_path = sys.argv[1] if len(sys.argv) > 1 else MODEL_PATH
    App(model_path).run()


if __name__ == "__main__":
    main()