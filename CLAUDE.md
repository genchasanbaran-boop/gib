# GİB Özelge Hukuki Arama Sistemi — Claude Talimatları

Bu proje, Gelir İdaresi Başkanlığı (GİB) özelgelerinde BM25 + Pinecone hibrit arama yapan bir MCP sunucusudur. 18.000+ özelge indekslenmiştir.

## MCP Araçları

Vergi hukuku sorularında şu MCP araçlarını kullan:

| Araç | Açıklama |
|------|----------|
| `search_gib_ozelge` | Anahtar kelime ile özelge ara (BM25 + Pinecone RRF) |
| `search_newest_gib_ozelge` | Tarih sıralı arama (en yeni önce) |
| `get_gib_ozelge_text` | Özelge tam metnini getir (rank veya ozelge_no ile) |
| `search_gib_ozelge_by_law` | Kanun/madde numarasına göre ara (örn. VUK md.11) |
| `summarize_gib_ozelge` | Özelgeyi Gemini AI ile özetle |
| `generate_gib_ozelge_report` | Kapsamlı hukuki araştırma raporu oluştur |
| `ask_question_on_ruling` | Belirli bir özelge hakkında soru sor |
| `generate_legal_document` | Dilekçe/mütalaa taslağı hazırla |
| `ai_rewrite_query` | Sorguyu hukuki terimlerle zenginleştir |
| `save_gib_ozelge` | Özelgeyi favorilere kaydet |
| `list_saved_gib_ozelges` | Kaydedilen özelgeleri listele |
| `gib_ozelge_status` | İndeks durumunu kontrol et |

## GİB Özelge — Önce Kaynak, Sonra Cevap

Bu kural **yalnızca** Gelir İdaresi, vergi mevzuatı, özelge, harç, KDV, gelir/kurumlar vergisi, 6306 kentsel dönüşüm, değer artışı, tapu harcı vb. sorularda uygulanır. Kod, genel sohbet ve GİB dışı konularda normal akış kullanılır.

### Zorunlu yanıt sırası

1. **İlgili özelge(ler)** — tablo; **en yeni `tarih` üstte**
2. **Cevap** — kullanıcının olayına göre; özelgelere atıfla
3. Doğrudan özelge yoksa bunu **açıkça** yaz; kanun / sirküler / GİB rehberi (**yıl** belirterek) kullan

Özelge vermeden doğrudan "sonuç/hesap" cevabı verme.

### Arama akışı (BM25 → tarih → seçim)

```text
Kullanıcı sorusu
  → ai_rewrite_query (MCP) — sorguyu hukuki terminolojiye dönüştür
  → search_gib_ozelge (MCP) — dönüştürülmüş sorgu ile ara
  → top 15–20 aday (BM25 + varsa Pinecone RRF)
  → konu/başlık ile alakasız adayları ele
  → kalanları tarih alanına göre azalan sırala
  → en yeni 1–3 özelgeyi tabloda göster
  → aynı konuda daha eski ama daha doğrudan özelge varsa:
       "İndekste daha yeni doğrudan özelge yok; hâlâ geçerli görüş" diye 2. satırda belirt
  → mükerrer ozelge_no tek satır
```

**Kritik:** BM25 skoru tek başına yeterli değil; **tarih + konu uyumu** birlikte değerlendirilir.

### Veri kaynakları

| Kaynak | Yol |
|--------|-----|
| MCP sunucusu | `gib-ozelge` (Claude Desktop MCP) |
| İndeks / arama | `C:\Users\gench\gib_botu\search_ozelge.py` |
| CSV | `C:\Users\gench\gib_botu\output\ozelgeler_tam_*.csv` |

MCP araçları: `search_gib_ozelge` → `get_gib_ozelge_text` (tam metin, rank veya ozelge_no).

### Zorunlu çıktı şablonu

```markdown
## İlgili özelge(ler) (en yeni önce)

| Tarih | Özelge no | Konu | GİB |
|-------|-----------|------|-----|
| YYYY-MM-DD | … | … | https://gib.gov.tr/… (varsa) |

*(Doğrudan özelge yoksa: "Bu konuda indekste [yıl] sonrası doğrudan özelge bulunamadı.")*

## Cevap

…
```

### Hukuki sınırlar (her GİB cevabının sonunda kısa)

- Özelge **talep sahibine özeldir**; farklı olayda GİB'e özelge talebi gerekebilir.
- En yeni özelge, kanun değişikliği sonrası **her zaman güncel** olmayabilir.
- Kesin vergi hesabı için **mali müşavir** önerilir; bu genel bilgidir.

### Tetikleyici anahtar kelimeler (örnek)

GİB, özelge, gelir vergisi, kurumlar vergisi, KDV, stopaj, tevkifat, damga vergisi, tapu harcı, değer artışı, GVK, KVK, 6306, kentsel dönüşüm, riskli yapı, emlak vergisi, beyanname.
