# gib-ozelge MCP — Claude Desktop Kurulum ve Sorun Giderme

## Bağlantı kontrolü

1. Claude Desktop'u açın
2. Sol alt köşedeki fiş/anahtar ikonuna tıklayın
3. `gib-ozelge` MCP sunucusu listelenmiş ve bağlı olmalı
4. Bağlı değilse Claude Desktop'u tamamen kapatıp yeniden açın

## Yapılandırma

Claude Desktop yapılandırma dosyası:
`%APPDATA%\Claude\claude_desktop_config.json`

```json
{
  "mcpServers": {
    "gib-ozelge": {
      "command": "C:\\Users\\gench\\gib_botu\\venv\\Scripts\\python.exe",
      "args": ["C:\\Users\\gench\\gib_botu\\mcp_server.py"],
      "cwd": "C:\\Users\\gench\\gib_botu"
    }
  }
}
```

## Claude Desktop'ta kullanım

Claude Desktop sohbetinde doğrudan vergi sorusu sorun. Claude, MCP araçlarını otomatik olarak kullanacaktır.

Örnek sorular:
- "Kira stopajı hakkında en güncel özelgeleri bul"
- "VUK madde 11'e göre özelgeleri listele"
- "Kentsel dönüşüm tapu harcı istisnası nasıl uygulanır?"

## CMD ile arama (MCP olmadan)

Komut İstemi (cmd) açın:

```cmd
cd /d C:\Users\gench\gib_botu
venv\Scripts\python.exe search_ozelge.py
```

Bu interaktif arama modunu başlatır. Sorgunuzu yazıp Enter'a basın.

## Sunucuyu elle test (PowerShell)

```powershell
cd C:\Users\gench\gib_botu
.\venv\Scripts\python.exe -c "import mcp_server; print(mcp_server.gib_ozelge_status())"
```

## Sık hatalar

| Belirti | Olası neden |
|---------|-------------|
| `Connection closed` | MCP hiç başlamadı; `cwd` yanlış; Python/venv yolu hatalı |
| `output/ dizininde CSV bulunamadı` | `cwd` `gib_botu` değil |
| İlk arama çok yavaş | Pinecone + embedding modeli yükleniyor; 10-15 sn bekleyin |
| Unicode/encoding hatası | mcp_server.py veya search_ozelge.py güncellenmemiş |
