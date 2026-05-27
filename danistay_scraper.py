#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Danıştay Karar Arama Selenium Scraper
Kamu Karar Arama Sistemindeki kararları Selenium ile çeker,
CAPTCHA algılandığında manuel çözüm için duraklar ve verileri RAG için kaydeder.
"""

import os
import sys
import time
import argparse
import logging
from datetime import datetime
import pandas as pd
from bs4 import BeautifulSoup
from dotenv import load_dotenv

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options

load_dotenv()

# Log Yapılandırması
log = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)

# Sabitler
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "./output")
DANI_DIR = os.path.join(OUTPUT_DIR, "danistay_txt")
CSV_PATH = os.path.join(OUTPUT_DIR, "danistay_kararlari.csv")

# Terminal Renkleri
class Color:
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    CYAN = "\033[96m"
    BOLD = "\033[1m"
    RESET = "\033[0m"

def _safe_filename(name: str) -> str:
    bad = set(r'\/:*?"<>|#^[\]') | set(range(32))
    result = "".join("_" if (ord(c) in bad or c in bad) else c for c in name)
    return result.strip("_ ") or "unnamed_karar"

def init_driver(headless: bool = False) -> webdriver.Chrome:
    """Chrome WebDriver'ı başlatır."""
    chrome_options = Options()
    if headless:
        chrome_options.add_argument("--headless=new")
    chrome_options.add_argument("--disable-gpu")
    chrome_options.add_argument("--window-size=1920,1080")
    chrome_options.add_argument("--no-sandbox")
    chrome_options.add_argument("--disable-dev-shm-usage")
    # Anti-bot önlemi için user agent ve otomasyon bayraklarını gizle
    chrome_options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
    chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
    chrome_options.add_experimental_option('useAutomationExtension', False)
    
    driver = webdriver.Chrome(options=chrome_options)
    # Navigator.webdriver bayrağını temizle
    driver.execute_cdp_cmd("Page.addScriptToEvaluateOnNewDocument", {
        "source": "Object.defineProperty(navigator, 'webdriver', {get: () => undefined})"
    })
    return driver

def scrape_danistay(query: str, limit: int = 15, delay: float = 1.5) -> pd.DataFrame:
    """
    Danıştay Karar Arama sitesine bağlanarak sorgu bazlı kararları kazır.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(DANI_DIR, exist_ok=True)

    driver = init_driver(headless=False)  # Manuel CAPTCHA çözebilmek için arayüzlü açıyoruz
    records = []

    try:
        log.info(f"Danıştay Karar Arama Portalına bağlanılıyor...")
        driver.get("https://karararama.danistay.gov.tr/")
        
        # Sayfanın yüklenmesini bekle
        time.sleep(3)

        print(f"\n{Color.YELLOW}{Color.BOLD}⚠️  YARI OTOMATİK TARAMA BAŞLATILDI!{Color.RESET}")
        print(f"{Color.CYAN}1. Arama kutusuna sorgunuz otomatik yazılacak veya siz yazabilirsiniz.{Color.RESET}")
        print(f"{Color.CYAN}2. Lütfen CAPTCHA (Resim Doğrulama) kodunu tarayıcıda elle çözüp arama yapın.{Color.RESET}")
        print(f"{Color.CYAN}3. Arama sonuçları listelendiğinde, bu terminale dönüp ENTER tuşuna basın.{Color.RESET}\n")

        # Kelime arama alanını bulmaya çalış
        try:
            search_input = WebDriverWait(driver, 10).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, "input[type='text'], input[placeholder*='kelime'], #aranacakKelime"))
            )
            search_input.clear()
            search_input.send_keys(query)
            log.info(f"Arama ifadesi yazıldı: '{query}'")
        except Exception:
            log.warning("Arama giriş kutusu otomatik bulunamadı, lütfen tarayıcıda kendiniz yazın.")

        # Kullanıcının CAPTCHA çözmesini ve aramayı tetiklemesini bekle
        input(f"{Color.GREEN}{Color.BOLD}👉 CAPTCHA'yı çözüp aramayı başlattıktan sonra devam etmek için ENTER tuşuna basın...{Color.RESET}")

        log.info("Kararlar parse ediliyor, lütfen tarayıcıyı kapatmayın...")
        time.sleep(2)

        # Sayfa kaynağını BeautifulSoup ile oku
        soup = BeautifulSoup(driver.page_source, "lxml")
        
        # Karar satırlarını bulmaya çalış. Danıştay karar portalı dinamik tablolara sahiptir.
        # Genellikle <tr> elementleri kararları içerir.
        rows = soup.find_all("tr")
        log.info(f"Toplam {len(rows)} satır/element algılandı.")

        scraped_count = 0
        for i, row in enumerate(rows):
            if scraped_count >= limit:
                break
                
            cells = [td.get_text(" ", strip=True) for td in row.find_all("td")]
            if len(cells) < 3:
                continue

            # Genellikle karar no, esas no hücrelerden birindedir. Hukuki künye parse et:
            esas_no = ""
            karar_no = ""
            tarih = datetime.now().strftime("%Y-%m-%d")
            baslik = f"Danıştay Kararı - {query}"
            konu = ""
            maddeler = ""
            
            # Esas ve karar no desenleri bul
            for cell in cells:
                cell_clean = cell.replace(" ", "").upper()
                if "E:" in cell_clean or "ESAS" in cell_clean:
                    esas_no = cell.strip()
                if "K:" in cell_clean or "KARAR" in cell_clean:
                    karar_no = cell.strip()
                if "/" in cell_clean and len(cell_clean) > 8 and cell_clean.replace("/", "").replace(".", "").isdigit():
                    # Tarih olabilir
                    tarih = cell.strip()

            # Esas no veya karar no yoksa muhtemelen veri satırı değildir
            if not esas_no and not karar_no:
                continue

            title = f"Danıştay Kararı Esas: {esas_no} Karar: {karar_no}"
            safe_name = _safe_filename(f"Danistay_{esas_no.replace('/', '_')}_{karar_no.replace('/', '_')}")
            
            # Karar metnini tıkla ve al (Opsiyonel: Eğer Selenium ile tek tek tıklamak gerekirse)
            # Şimdilik satırın hücresindeki metin özetini veya varsa tüm metni konu/karar metni yapıyoruz.
            karar_metni = "\n".join(cells)
            
            # Eğer karar metnini okumak için satıra tıklamak gerekiyorsa:
            try:
                # Selenium ile ilgili satırdaki tıklanabilir elemanı bulup tıklamayı deneyebiliriz
                elements = driver.find_elements(By.XPATH, f"//tr[{i+1}]//a | //tr[{i+1}]//td")
                if elements:
                    # İlk tıklanabilir elemana tıkla
                    elements[0].click()
                    time.sleep(delay)
                    # Karar detay modalı veya yeni sayfa açıldıysa içeriği oku
                    detail_soup = BeautifulSoup(driver.page_source, "lxml")
                    detail_text = detail_soup.get_text(separator="\n", strip=True)
                    # Modal kapatma butonuna tıkla
                    close_buttons = driver.find_elements(By.CSS_SELECTOR, "button[class*='close'], .modal-footer button, button[class*='kapat']")
                    if close_buttons:
                        close_buttons[0].click()
                        time.sleep(0.5)
                    karar_metni = detail_text
            except Exception:
                pass  # Tıklama başarısız olursa satırdaki hücre metinleriyle devam et

            rec = {
                "id": 100000 + scraped_count,
                "esas_no": esas_no,
                "karar_no": karar_no,
                "tarih": tarih,
                "baslik": title,
                "konu": f"{query} Uyuşmazlığı",
                "ilgili_maddeler": maddeler or "Belirtilmemiş",
                "url": driver.current_url,
                "karar_metni": karar_metni
            }
            records.append(rec)
            
            # Ayrı .txt dosyası olarak kaydet (RAG bağlamı için)
            txt_path = os.path.join(DANI_DIR, f"{safe_name}.txt")
            with open(txt_path, "w", encoding="utf-8") as fh:
                fh.write(f"Mahkeme      : Danıştay Başkanlığı\n")
                fh.write(f"Esas No      : {esas_no}\n")
                fh.write(f"Karar No     : {karar_no}\n")
                fh.write(f"Karar Tarihi : {tarih}\n")
                fh.write(f"Arama Sorgusu: {query}\n")
                fh.write("\n" + "═" * 60 + "\n\n")
                fh.write(karar_metni)

            scraped_count += 1
            log.info(f"✓ Karar {scraped_count}/{limit} kazındı: E:{esas_no} K:{karar_no}")

    finally:
        driver.quit()

    df = pd.DataFrame(records)
    if not df.empty:
        # Mevcut CSV varsa üzerine ekle veya yeni oluştur
        if os.path.exists(CSV_PATH):
            try:
                old_df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
                df = pd.concat([old_df, df], ignore_index=True).drop_duplicates(subset=["esas_no", "karar_no"])
            except Exception:
                pass
        df.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")
        log.info(f"✅ Toplam {len(df)} Danıştay kararı yerel veritabanına kaydedildi: {CSV_PATH}")
    else:
        log.warning("Herhangi bir karar kazınamadı veya kaydedilemedi.")
    
    return df

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Danıştay Karar Arama Selenium Scraper")
    p.add_argument("--query", required=True, help="Aranacak hukuki anahtar kelime veya uyuşmazlık konusu")
    p.add_argument("--limit", type=int, default=10, help="Çekilecek maksimum karar sayısı")
    p.add_argument("--delay", type=float, default=1.5, help="Sayfa geçiş ve tıklama gecikmesi (saniye)")
    args = p.parse_args()

    scrape_danistay(query=args.query, limit=args.limit, delay=args.delay)
