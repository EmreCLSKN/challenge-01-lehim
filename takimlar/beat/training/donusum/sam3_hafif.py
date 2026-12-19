# dosya: sam3_hafif.py — v2 (DETR katmanı çıkarma eklendi): SAM3'ün eğitimsiz küçültülmüş hâli (yalnız insan + araç)
#
# Ağırlıklar Meta'nın SAM3'ünden aynen gelir; hiçbir şey eğitilmez. Yapılanlar:
#   1. Metin kodlayıcısı (353,5 M) atılır: "person" ve "vehicle" metin gömülümü bir kez hesaplanıp sabit olarak gömülür.
#   2. Video izleyici (20 M) ve kutu istemi kodlayıcısı (8 M) atılır: ikisi de tek karede metinle aramada kullanılmıyor.
#   3. Maske kolu istenirse atılır (yalnız kutu).
#   4. Giriş küçültülür: pencere (24x24 parça = 336 piksel) katlarında, dikdörtgen olabilir.
#   5. Görüntü kodlayıcısından seçilen katmanlar çıkarılır (32 katmanlı, artık bağlantılı: çıkarılan katman atlanır).
import math
import types

import cv2
import numpy as np
import torch
import torch.nn as nn
from transformers import Sam3Model, Sam3Processor
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.models.sam3.modeling_sam3 import box_cxcywh_to_xyxy, inverse_sigmoid

# ==== AYARLAR (buradan değiştir) ====
MODEL_DIR = r"D:\sam3-model"
PROMPTS = ["person", "vehicle"]      # sıra = sınıf numarası (0 insan, 1 araç)
PATCH, WINDOW = 14, 24
TRAINED_GRID = 72                    # SAM3'ün eğitildiği ızgara (1008 / 14)
# Ölçümle seçilen, çıkarılınca uyumu neredeyse düşürmeyen katmanlar (4_katman_at.py ve 7_cozucu_at.py)
DROP_VISION = [30, 29, 31, 26, 21, 22, 5, 3, 24, 27]   # 32 katmandan 10'u
DROP_DETR_ENCODER = [4]                                 # 6 katmandan 1'i


def global_rope(grid_h, grid_w, head_dim=64, theta=10000.0):
    """Genel dikkat katmanlarının döner konum kodu. Özgünü 72x72 ızgarayı 0-24 aralığına ölçekler; burada da her eksen
    0-24'e ölçeklenir ki model eğitimde gördüğü konum aralığının dışına çıkmasın."""
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 4)[: head_dim // 4].float() / head_dim))
    # Hücre MERKEZLERİ özgün ızgaradaki yerine taşınır: (i+0.5)/ızgara*72 - 0.5; 72'lik ızgarada tam olarak i verir
    place = lambda count: ((torch.arange(count).float() + 0.5) * TRAINED_GRID / count - 0.5) * WINDOW / TRAINED_GRID
    rows, cols = torch.meshgrid(place(grid_h), place(grid_w), indexing="ij")
    angle = torch.cat([torch.outer(cols.flatten(), freqs), torch.outer(rows.flatten(), freqs)], -1).repeat_interleave(2, -1)
    return angle.cos(), angle.sin()


def corrected_position_map(grid_h, grid_w, features=128, temperature=10000.0):
    """DETR'ın sinüs konum haritası. Özgünü hücreyi (i+1)/ızgara sayar; yani merkezden 0.5/72 ileride. Küçük ızgarada bu
    pay büyür ve kutular kayar (336'da görüntünün %1.4'ü). Burada pay her ızgarada 0.5/72'de tutulur."""
    place = lambda count: ((torch.arange(count).float() + 0.5) / count + 0.5 / TRAINED_GRID) * 2 * math.pi
    rows, cols = torch.meshgrid(place(grid_h), place(grid_w), indexing="ij")
    power = temperature ** (2 * torch.div(torch.arange(features), 2, rounding_mode="floor") / features)
    encode = lambda t: torch.stack(((t[..., None] / power)[..., 0::2].sin(), (t[..., None] / power)[..., 1::2].cos()), -1).flatten(-2)
    return torch.cat((encode(rows), encode(cols)), -1).permute(2, 0, 1)[None]


class LightSam3(nn.Module):
    """forward(goruntu[1,3,H,W]) -> skor[2,200], kutu[2,200,4] (0-1, xyxy) ve istenirse maske logitleri."""

    def __init__(self, grid_h=72, grid_w=72, drop_layers=(), drop_detr=(), with_masks=False, dtype=torch.bfloat16, device="cuda"):
        super().__init__()
        full = Sam3Model.from_pretrained(MODEL_DIR, dtype=dtype).eval()
        tokenizer = Sam3Processor.from_pretrained(MODEL_DIR)
        features = []
        with torch.no_grad():
            full.text_encoder.to(device), full.text_projection.to(device)
            for prompt in PROMPTS:
                tokens = tokenizer(text=prompt, return_tensors="pt").to(device)
                valid = int(tokens["attention_mask"].sum())
                # Dolgu sözcükleri (32'ye tamamlama) atılır: maskeyle zaten yok sayılıyorlardı
                features.append(full.get_text_features(**tokens).pooler_output[:, :valid].cpu())
        if len({f.shape[1] for f in features}) != 1:
            raise ValueError("istemlerin sözcük sayısı farklı; aynı uzunlukta istem seçin")
        self.register_buffer("text_features", torch.cat(features))
        self.vision_encoder, self.detr_encoder = full.vision_encoder, full.detr_encoder
        self.detr_decoder, self.dot_product_scoring = full.detr_decoder, full.dot_product_scoring
        self.mask_decoder = full.mask_decoder if with_masks else None
        self.full_layers = list(self.vision_encoder.backbone.layers)
        neck = self.vision_encoder.neck
        # Boyun çıkışları: 4x, 2x, 1x, 0.5x. Sonuncusu hiç kullanılmıyor; 4x ve 2x yalnız maske için
        neck.fpn_layers = nn.ModuleList(neck.fpn_layers[:3] if with_masks else [neck.fpn_layers[2]])
        self.detr_encoder.layers = nn.ModuleList(l for i, l in enumerate(self.detr_encoder.layers) if i not in set(drop_detr))
        self.set_grid(grid_h, grid_w)
        self.drop(drop_layers)
        self.to(device)

    def set_grid(self, grid_h, grid_w):
        self.grid_h, self.grid_w = grid_h, grid_w
        cos, sin = global_rope(grid_h, grid_w)
        for layer in self.full_layers:
            if layer.window_size == 0:
                reference = layer.rotary_emb.rope_embeddings_cos
                layer.rotary_emb.rope_embeddings_cos = cos.to(reference.device, reference.dtype)
                layer.rotary_emb.rope_embeddings_sin = sin.to(reference.device, reference.dtype)

        # Çözücünün göreli konum yanlılığı hücreyi i/ızgara (sol kenar) sayar: merkezden 0.5/72 geride. Aynı düzeltme
        def coords(decoder, height, width, dtype, device):
            place = lambda count: (torch.arange(count, device=device, dtype=torch.float32) + 0.5) / count - 0.5 / TRAINED_GRID
            return place(grid_h).to(dtype), place(grid_w).to(dtype)

        self.detr_decoder._get_coords = types.MethodType(coords, self.detr_decoder)
        reference = self.text_features
        self.position_map = corrected_position_map(grid_h, grid_w).to(reference.device, reference.dtype)

    def drop(self, drop_layers):
        self.vision_encoder.backbone.layers = nn.ModuleList(
            layer for index, layer in enumerate(self.full_layers) if index not in set(drop_layers))

    def forward(self, pixel_values):
        vision = self.vision_encoder(pixel_values)
        count = self.text_features.shape[0]
        # Görüntü bir kez kodlanır; iki istem (insan, araç) yığın olarak birlikte aranır
        feature_maps = [level.expand(count, -1, -1, -1) for level in vision.fpn_hidden_states]
        position_map = self.position_map.to(feature_maps[-1]).expand(count, -1, -1, -1)
        encoded = self.detr_encoder(vision_features=[feature_maps[-1]], text_features=self.text_features,
                                    vision_pos_embeds=[position_map], text_mask=None)
        decoded = self.detr_decoder(vision_features=encoded.last_hidden_state, text_features=encoded.text_features,
                                    vision_pos_encoding=encoded.pos_embeds_flattened, text_mask=None,
                                    spatial_shapes=encoded.spatial_shapes)
        last = decoded.intermediate_hidden_states[-1:]
        offsets = self.detr_decoder.box_head(last)
        boxes = box_cxcywh_to_xyxy((inverse_sigmoid(decoded.reference_boxes[-1:]) + offsets).sigmoid())[0]
        logits = self.dot_product_scoring(decoder_hidden_states=last, text_features=encoded.text_features,
                                          text_mask=None).squeeze(-1)[0]
        scores = logits.sigmoid() * decoded.presence_logits[-1].sigmoid()
        if self.mask_decoder is None:
            return scores, boxes
        masks = self.mask_decoder(decoder_queries=last[0], backbone_features=feature_maps,
                                  encoder_hidden_states=encoded.last_hidden_state,
                                  prompt_features=self.text_features, prompt_mask=None).pred_masks
        return scores, boxes, masks


def preprocess(image_bgr, grid_h, grid_w):
    """SAM3'ün ön işlemesi: doğrudan giriş boyuna esnetme (en boy oranı korunmaz), RGB, -1..1."""
    size = (grid_w * PATCH, grid_h * PATCH)
    shrink = size[0] < image_bgr.shape[1]
    resized = cv2.resize(image_bgr, size, interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)
    return (resized[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 127.5 - 1.0).copy()
