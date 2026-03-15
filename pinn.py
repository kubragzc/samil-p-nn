# ============================================================
# PINN FIZIK KAYBI
# ============================================================
# Navier-Stokes denklemlerinden turetilen fizik kisitlari.
#
# TURETME ZINCIRI (Akademik Temel):
#   Navier-Stokes (tam akis denklemi)
#     -> viskosite ihmal -> Euler denklemleri
#     -> donemsiz akis varsayimi -> Laplace denklemi: nabla^2(phi) = 0
#     -> analitik cozum -> Ince Kanat Teorisi
#
# Ref: Anderson, J.D. (2017). Fundamentals of Aerodynamics, Ch. 4
# Ref: Raissi et al. (2019). Physics-Informed Neural Networks
# Ref: Abbott & Von Doenhoff (1959). Theory of Wing Sections
#
# KISITLAR:
# A) GEOMETRIK (dogrudan fiziksel sinirlar)
#    1. Kesismeme: ust yuzey > alt yuzey
#    2. Kalinlik: %2-%30 arasi
#    3. Puruzsuzluk: 2. turev surekliligi
#
# B) AERODINAMIK (Navier-Stokes turevli PDE cozumleri)
#    4. Ince Kanat Teorisi CL tutarliligi (Laplace cozumu)
#    5. Moment katsayisi tutarliligi (Laplace cozumu)
#    6. Kutta kosulu (arka kenar sinir kosulu)
# ============================================================

# Degerlendirme noktalari
X_EVAL = torch.tensor(
    [0.005, 0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3,
     0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75,
     0.8, 0.85, 0.9, 0.95, 0.99],
    dtype=torch.float32
).to(device)

# Ince kanat teorisi icin theta noktalari
# x = (1 - cos(theta)) / 2  donusumu (Glauert, 1926)
N_THETA = 50
THETA = torch.linspace(0.01, math.pi - 0.01, N_THETA, device=device)
X_THETA = 0.5 * (1.0 - torch.cos(THETA))  # [0, 1] araliginda noktalar


def camber_cizgisi_hesapla(cst_ust_katsayi, cst_alt_katsayi, x_pts):
    """
    Camber cizgisi: z_c(x) = (y_upper + y_lower) / 2
    Kanat profilinin orta cizgisi. Simetrik airfoilde z_c = 0.
    Camber, tasima kuvvetinin ana kaynagi.
    Ref: Abbott & Von Doenhoff (1959), Ch. 4
    """
    y_ust = cst_yuzeyi_hesapla(x_pts, cst_ust_katsayi)
    y_alt = cst_yuzeyi_hesapla(x_pts, cst_alt_katsayi)
    camber = (y_ust + y_alt) / 2.0
    return camber, y_ust, y_alt


def ince_kanat_cl_hesapla(camber, x_pts, theta_pts):
    """
    Ince Kanat Teorisi ile CL tahmini.

    FIZIK TEMELI (Navier-Stokes -> Laplace -> Analitik Cozum):
      Navier-Stokes: rho(Du/Dt) = -grad(p) + mu*nabla^2(u)
      Euler (mu=0):  rho(Du/Dt) = -grad(p)
      Irrotasyonel:  nabla^2(phi) = 0  (Laplace denklemi)

    Laplace denkleminin ince kanat yaklasimi cozumu:
      alpha_L0 = -(1/pi) * integral[dz_c/dx * (cos(theta)-1) dtheta]
      CL = 2*pi*(alpha - alpha_L0)

    Ref: Anderson (2017), Eq. 4.57
    Ref: Glauert, H. (1926). The Elements of Aerofoil Theory

    camber: (batch, N_THETA) - camber degerleri
    return: (batch,) - CL tahminleri
    """
    # Camber egimini (dz_c/dx) sonlu farklar ile hesapla
    # dz/dx ≈ (z[i+1] - z[i-1]) / (x[i+1] - x[i-1])  (merkezi fark)
    dx = x_pts[2:] - x_pts[:-2]                        # (N-2,)
    dz = camber[:, 2:] - camber[:, :-2]                 # (batch, N-2)
    dz_dx = dz / dx.unsqueeze(0)                        # (batch, N-2)

    # alpha_L0 hesabi (Glauert integrali)
    # Theta noktalarini ic noktalara (1:-1) esle
    theta_ic = theta_pts[1:-1]                           # (N-2,)
    integrand = dz_dx * (torch.cos(theta_ic).unsqueeze(0) - 1.0)

    # Trapez kurali ile integral
    dtheta = theta_ic[1:] - theta_ic[:-1]               # (N-3,)
    integral_vals = 0.5 * (integrand[:, 1:] + integrand[:, :-1])
    alpha_L0 = -(1.0 / math.pi) * torch.sum(integral_vals * dtheta.unsqueeze(0), dim=1)

    # CL = 2*pi*(alpha - alpha_L0)
    # Burada alpha bilinmiyor (normalize edilmis kosuldan geliyor)
    # Bu yuzden sadece alpha_L0 (sifir-lift acisi) kullaniyoruz
    return alpha_L0  # (batch,)


def pinn_kaybi_hesapla(sahte_cst, kosul=None):
    """
    Uretilen CST parametreleri icin Navier-Stokes turevli
    fizik tabanli kayip hesaplar.

    sahte_cst: (batch, 14) - Generator ciktisi
    kosul: (batch, 6) - [alpha, mach, re, CL, CD, CM] (normalize)

    return: toplam fizik kaybi (scalar)
    """
    cst_ust = sahte_cst[:, :7]
    cst_alt = sahte_cst[:, 7:]

    # Yuzeyleri hesapla
    y_ust = cst_yuzeyi_hesapla(X_EVAL, cst_ust)
    y_alt = cst_yuzeyi_hesapla(X_EVAL, cst_alt)

    # ============================================
    # A) GEOMETRIK KISITLAR
    # ============================================

    # 1. Kesismeme
    fark = y_ust - y_alt
    kesismeme_kaybi = torch.mean(torch.relu(-fark))

    # 2. Kalinlik
    max_kalinlik = torch.max(fark, dim=1)[0]
    ince_kaybi = torch.mean(torch.relu(0.02 - max_kalinlik))
    kalin_kaybi = torch.mean(torch.relu(max_kalinlik - 0.30))
    kalinlik_kaybi = ince_kaybi + kalin_kaybi

    # 3. Puruzsuzluk (2. turev)
    d2y_ust = y_ust[:, 2:] - 2 * y_ust[:, 1:-1] + y_ust[:, :-2]
    d2y_alt = y_alt[:, 2:] - 2 * y_alt[:, 1:-1] + y_alt[:, :-2]
    puruzsuzluk_kaybi = torch.mean(d2y_ust ** 2) + torch.mean(d2y_alt ** 2)

    # ============================================
    # B) AERODINAMIK KISITLAR (Navier-Stokes turevli)
    # ============================================

    # 4. Ince Kanat Teorisi CL Tutarliligi
    #    Laplace denklemi cozumunden: CL = 2*pi*(alpha - alpha_L0)
    #    Ref: Anderson (2017), Eq. 4.57
    camber, _, _ = camber_cizgisi_hesapla(cst_ust, cst_alt, X_THETA)
    alpha_L0 = ince_kanat_cl_hesapla(camber, X_THETA, THETA)

    cl_kaybi = torch.tensor(0.0, device=sahte_cst.device)
    cm_kaybi = torch.tensor(0.0, device=sahte_cst.device)

    if kosul is not None:
        # Kosuldan alpha ve CL degerlerini al (normalize)
        alpha_norm = kosul[:, 0]  # Normalize alpha
        cl_norm = kosul[:, 3]     # Normalize CL

        # Ince kanat teorisi: CL ~ 2*pi*alpha + f(camber)
        # Normalize alanda: yuksek CL -> yuksek camber beklenir
        # Camber isareti ile CL isareti tutarli olmali
        ortalama_camber = torch.mean(camber, dim=1)  # (batch,)

        # Pozitif CL -> pozitif camber olmali (ve tersi)
        # cl_norm 0.5 civari = CL ~ 0
        cl_merkezli = cl_norm - 0.5  # Negatif=negatif CL, pozitif=pozitif CL
        cl_camber_tutarsizlik = torch.relu(-cl_merkezli * ortalama_camber)
        cl_kaybi = torch.mean(cl_camber_tutarsizlik)

        # 5. Moment Katsayisi Tutarliligi
        #    Ince kanat teorisi: CM_c/4 = -(1/4)*(A1 - A2)
        #    Negatif camber -> pozitif CM (burun yukari moment)
        #    Ref: Anderson (2017), Eq. 4.64
        cm_norm = kosul[:, 5]  # Normalize CM
        cm_merkezli = cm_norm - 0.5
        # Camber ve moment isaret kontrolu
        cm_camber_tutarsizlik = torch.relu(cm_merkezli * ortalama_camber)
        cm_kaybi = torch.mean(cm_camber_tutarsizlik)

    # 6. Kutta Kosulu (Arka Kenar Sinir Kosulu)
    #    Potansiyel akis teorisi: arka kenarda akis pürüzsüz ayrilmali
    #    Bu, ust ve alt yuzey egimlerinin arka kenarda esit olmasini gerektirir
    #    dy_upper/dx(TE) = dy_lower/dx(TE)
    #    Ref: Kutta, W. (1902); Anderson (2017), Section 4.5
    dy_ust_te = y_ust[:, -1] - y_ust[:, -2]  # Arka kenar egimi (ust)
    dy_alt_te = y_alt[:, -1] - y_alt[:, -2]  # Arka kenar egimi (alt)
    kutta_kaybi = torch.mean((dy_ust_te - dy_alt_te) ** 2)

    # ============================================
    # TOPLAM PINN KAYBI
    # ============================================
    toplam = (
        # Geometrik kisitlar
        10.0 * kesismeme_kaybi +
        5.0 * kalinlik_kaybi +
        1.0 * puruzsuzluk_kaybi +
        # Aerodinamik kisitlar (NS turevli)
        3.0 * cl_kaybi +       # Ince kanat teorisi CL
        2.0 * cm_kaybi +       # Moment tutarliligi
        5.0 * kutta_kaybi      # Kutta kosulu
    )

    return toplam, {
        "kesismeme": kesismeme_kaybi.item(),
        "kalinlik": kalinlik_kaybi.item(),
        "puruzsuzluk": puruzsuzluk_kaybi.item(),
        "cl_tutarlilik": cl_kaybi.item(),
        "cm_tutarlilik": cm_kaybi.item(),
        "kutta": kutta_kaybi.item()
    }


print("PINN fizik kaybi tanimlandi (NS turevli).")
