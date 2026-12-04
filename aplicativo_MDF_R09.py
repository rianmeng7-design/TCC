import numpy as np
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import os


def atualizar_imagem():
    tipo = tipo_carga.get()
    cc = tipo_cc.get()

    if cc == 1:
        base = "biapoiada"
    elif cc == 2:
        base = "balanco"
    else:
        base = "biengastada"

    if tipo == 1:
        caminho = f"viga_{base}_uniforme.png"
    else:
        caminho = f"viga_{base}_linear.png"

    # Localiza as imagens na pasta do aplicativo, independentemente do diretorio atual.
    caminho = os.path.join(os.path.dirname(os.path.abspath(__file__)), caminho)
    if not os.path.exists(caminho):
        label_img.config(
            text=f"Imagem nao encontrada:\n{caminho}",
            image=""
        )
        label_img.image = None
        return

    img = Image.open(caminho)
    img = img.resize((300, 200))
    img_tk = ImageTk.PhotoImage(img)

    label_img.config(image=img_tk, text="")
    label_img.image = img_tk


def atualizar_campos():
    if tipo_carga.get() == 1:
        entry_q.config(state="normal")
        entry_q0.config(state="disabled")
        entry_qL.config(state="disabled")
    else:
        entry_q.config(state="disabled")
        entry_q0.config(state="disabled")
        entry_qL.config(state="normal")

    # A intensidade inicial da carga triangular permanece fixa em zero.
    entry_q0.config(state="normal")
    entry_q0.delete(0, tk.END)
    entry_q0.insert(0, "0")
    entry_q0.config(state="disabled")
    atualizar_imagem()

# TEXTOS DIDATICOS
def texto_carga(tipo, q=None, qL_val=None):
    if tipo == 1:
        if q is not None and len(q) > 0:
            return f"Carga uniforme:\nq(x) = {q[0]/1e3:.4f} kN/m"
        return "Carga uniforme:\nq(x) = q"

    if tipo == 2:
        # qL vem da entrada da interface, e nao do ultimo no interno.
        if qL_val is not None:
            return (
                "Carga triangular crescente (q0 = 0):\n"
                "q(x) = qL*x/L\n"
                "q0 = 0.0000 kN/m\n"
                f"qL = {qL_val:.4f} kN/m"
            )
        return "Carga triangular crescente (q0 = 0):\nq(x) = qL*x/L"

    return "Carga n\u00e3o identificada"


def texto_cc(cc):
    if cc == 1:
        return (
            "Biapoiada:\n"
            "w(0) = 0\n"
            "w(L) = 0\n"
            "w''(0) = 0\n"
            "w''(L) = 0"
        )

    elif cc == 2:
        return (
            "Balan\u00e7o (engastada \u00e0 esquerda, livre \u00e0 direita):\n"
            "w(0) = 0\n"
            "w'(0) = 0\n"
            "w''(L) = 0\n"
            "w'''(L) = 0"
        )

    elif cc == 3:
        return (
            "Bi-engastada:\n"
            "w(0) = 0\n"
            "w'(0) = 0\n"
            "w(L) = 0\n"
            "w'(L) = 0"
        )

    return "Condicao de contorno nao identificada"


def nome_cc(cc):
    if cc == 1:
        return "Biapoiada"
    elif cc == 2:
        return "Balanco (Engastada-Livre)"
    elif cc == 3:
        return "Bi-engastada"
    return "Nao identificada"


def gerar_equacoes_nodais(A, b):
    eqs = []
    N = A.shape[0]

    for i in range(N):
        termos = []

        for j in range(N):
            coef = A[i, j]

            if abs(coef) > 1e-12:
                if coef == 1:
                    termos.append(f"w{j+1}")
                elif coef == -1:
                    termos.append(f"-w{j+1}")
                else:
                    termos.append(f"{coef:.0f}*w{j+1}")

        lhs = " + ".join(termos).replace("+ -", "- ")
        rhs = f"{b[i]:.6e}"
        eqs.append(f"N\u00f3 {i+1}: {lhs} = {rhs}")

    return "\n".join(eqs)


def matriz_para_texto(M, nome="A"):
    linhas = [f"{nome} ="]

    for linha in M:
        linhas.append("[" + "  ".join(f"{v:8.3f}" for v in linha) + "]")

    return "\n".join(linhas)


def vetor_para_texto(v, nome="b"):
    linhas = [f"{nome} ="]

    for i, val in enumerate(v, start=1):
        linhas.append(f"{nome}{i} = {val:.6e}")

    return "\n".join(linhas)

# MONTAGEM DO SISTEMA MDF
def montar_sistema_mdf(L, E, I, N, tipo, cc, q_val=None, q0_val=None, qL_val=None):
    dx = L / (N + 1)
    n_incognitas = N + 1 if cc == 2 else N
    x = dx * np.arange(1, n_incognitas + 1)

    if tipo == 1:
        q = np.full(n_incognitas, q_val * 1e3)

    elif tipo == 2:
        if q0_val is not None and q0_val != 0:
            raise ValueError("A carga triangular exige q0 = 0.")
        if qL_val is None:
            raise ValueError("Informe a intensidade qL da carga triangular.")
        q = (qL_val * x / L) * 1e3

    else:
        raise ValueError("Tipo de carga invalido.")

    lam = dx**4 / (E * I)
    b = q * lam
    A = np.zeros((n_incognitas, n_incognitas))
    m = n_incognitas

    for i in range(m):

        if cc == 1:
            if i == 0:
                A[i, i] = 5
                A[i, i+1] = -4
                A[i, i+2] = 1

            elif i == N - 1:
                A[i, i] = 5
                A[i, i-1] = -4
                A[i, i-2] = 1

            else:
                A[i, i] = 6
                if i - 1 >= 0:
                    A[i, i-1] = -4
                if i + 1 < N:
                    A[i, i+1] = -4
                if i - 2 >= 0:
                    A[i, i-2] = 1
                if i + 2 < N:
                    A[i, i+2] = 1

        elif cc == 2:
            if i == 0:
                A[i, i] = 7
                A[i, i+1] = -4
                A[i, i+2] = 1

            elif i == 1:
                A[i, i] = 6
                A[i, i-1] = -4
                A[i, i+1] = -4
                if i + 2 < N:
                    A[i, i+2] = 1

            elif i == m - 2:
                if i - 2 >= 0:
                    A[i, i-2] = 1
                A[i, i-1] = -4
                A[i, i] = 5
                A[i, i+1] = -2

            elif i == m - 1:
                A[i, i-2] = 2
                A[i, i-1] = -4
                A[i, i] = 2

            else:
                A[i, i] = 6
                A[i, i-1] = -4
                A[i, i+1] = -4
                A[i, i-2] = 1
                A[i, i+2] = 1

        elif cc == 3:
            if i == 0:
                A[i, i] = 7
                A[i, i+1] = -4
                A[i, i+2] = 1

            elif i == N - 1:
                A[i, i] = 7
                A[i, i-1] = -4
                A[i, i-2] = 1

            else:
                A[i, i] = 6
                if i - 1 >= 0:
                    A[i, i-1] = -4
                if i + 1 < N:
                    A[i, i+1] = -4
                if i - 2 >= 0:
                    A[i, i-2] = 1
                if i + 2 < N:
                    A[i, i+2] = 1

        else:
            raise ValueError("Condicao de contorno invalida.")

    return A, b, q, x, dx, lam


def resolver_mdf(L, E, I, N, tipo, cc, q_val=None, q0_val=None, qL_val=None):
    A, b, q, x, dx, lam = montar_sistema_mdf(
        L, E, I, N, tipo, cc, q_val, q0_val, qL_val
    )

    y_internal = np.linalg.solve(A, b)

    if cc == 2:
        y = np.zeros(N + 2)
        y[0] = 0
        y[1:] = y_internal
        x_full = np.linspace(0, L, N + 2)

    else:
        y = np.zeros(N + 2)
        y[1:-1] = y_internal
        x_full = np.linspace(0, L, N + 2)

    return x_full, y, y_internal, A, b, q, dx, lam

# JANELA DIDATICA DO MDF
def abrir_janela_mdf(L, E, I, N, dx, tipo, cc, q, lam, A, b, y_internal, qL_val=None):
    janela_mdf = tk.Toplevel(janela)
    janela_mdf.title("Detalhamento Did\u00e1tico do MDF")
    janela_mdf.geometry("800x600")

    frame_principal = ttk.Frame(janela_mdf)
    frame_principal.pack(fill="both", expand=True, padx=10, pady=10)

    texto = tk.Text(frame_principal, wrap="word", font=("Courier New", 10))
    scroll = ttk.Scrollbar(frame_principal, orient="vertical", command=texto.yview)
    texto.configure(yscrollcommand=scroll.set)

    texto.pack(side="left", fill="both", expand=True)
    scroll.pack(side="right", fill="y")

    bloco1 = (
        "-> BLOCO 1: MODELO CONTINUO\n\n"
        "Equa\u00e7\u00e3o governante:\n"
        "EI * d^4w/dx^4 = q(x)\n\n"
        f"Tipo de carga:\n{texto_carga(tipo, q, qL_val)}\n\n"
        "Relacao entre condicao de contorno e equivalencia matematica:\n"
        f"{texto_cc(cc)}\n"
    )

    bloco2 = (
        "\n-> BLOCO 2: MALHA E STENCIL\n\n"
        f"Condicao de contorno selecionada: {nome_cc(cc)}\n"
        f"N\u00famero de n\u00f3s internos: N = {N}\n"
        "Espacamento da malha:\n"
        f"dx = L/(N+1) = {L:.6f}/({N}+1) = {dx:.6e} m\n\n"
        "Stencil usado para a 4a derivada:\n"
        "w_(i-2) - 4w_(i-1) + 6w_i - 4w_(i+1) + w_(i+2)\n\n"
        f"Par\u00e2metro lambda = dx^4/(EI) = {lam:.6e}\n"
    )

    bloco3 = (
        "\n-> BLOCO 3: EQUACOES DO MDF EM CADA NO\n\n"
        f"{gerar_equacoes_nodais(A, b)}\n"
    )

    bloco4 = (
        "\n-> BLOCO 4: SISTEMA LINEAR E SOLUCAO\n\n"
        "Sistema linear resultante:\n"
        "A * w = b\n\n"
        f"{matriz_para_texto(A, 'A')}\n\n"
        f"{vetor_para_texto(b, 'b')}\n\n"
        "Solucao discreta obtida:\n"
        f"{vetor_para_texto(y_internal, 'w')}\n"
    )

    texto.insert("1.0", bloco1 + bloco2 + bloco3 + bloco4)
    texto.config(state="disabled")


# COMPARACAO COM ROARK (1965) - 4a EDICAO, CAP. 8, TABELA III.
# Apenas cargas uniformes ou triangulares crescentes (q0 = 0).
# A referencia e calculada diretamente pelos coeficientes tabulados;
# nao ha integracao da equacao diferencial na rotina analitica.
def deflexao_maxima_analitica(L, E, I, tipo, cc,
                             q_val=None, q0_val=None, qL_val=None):
    if L <= 0 or E <= 0 or I <= 0:
        raise ValueError("L, E e I devem ser positivos.")
    if cc not in (1, 2, 3):
        raise ValueError("Condicao de contorno invalida.")

    # Casos 13, 3 e 33 de Roark: carga uniforme.
    if tipo == 1:
        if q_val is None:
            raise ValueError("Informe a carga uniforme q.")
        coef = {1: 5 / 384, 2: 1 / 8, 3: 1 / 384}[cc]
        intensidade = abs(q_val) * 1e3

    # Casos 15, 7 e 35 de Roark: triangular crescente, q0 = 0.
    elif tipo == 2:
        if q0_val is not None and q0_val != 0:
            raise ValueError("A carga triangular exige q0 = 0.")
        if qL_val is None:
            raise ValueError("Informe a intensidade qL da carga triangular.")
        # Mantem-se os coeficientes arredondados impressos por Roark.
        coef = {1: 0.01304 / 2, 2: 11 / 120, 3: 0.002617 / 2}[cc]
        intensidade = abs(qL_val) * 1e3
    else:
        raise ValueError("Tipo de carga invalido.")

    return coef * intensidade * L**4 / (E * I)


def plotar_convergencia(L, E, I, tipo, cc, q_val=None, q0_val=None, qL_val=None):
    # Inclui a malha de 5 nos utilizada na verificacao do TCC.
    Ns = np.array([5, *range(10, 201, 10)])
    w_num = []

    for N_teste in Ns:
        _, y, _, _, _, _, _, _ = resolver_mdf(
            L, E, I, N_teste, tipo, cc, q_val, q0_val, qL_val
        )
        w_num.append(np.max(np.abs(y)))

    w_num = np.array(w_num)
    w_analitica = deflexao_maxima_analitica(
        L, E, I, tipo, cc, q_val, q0_val, qL_val
    )

    fig_comp, (ax_comp, ax_erro) = plt.subplots(
        2, 1, figsize=(9, 7), sharex=True
    )

    ax_comp.plot(Ns, w_num * 1e6, "o-", label="Numerica (MDF)")
    ax_comp.axhline(
        w_analitica * 1e6, linestyle="--", color="black",
        label=f"Analitica: {w_analitica * 1e6:.3f} \u00b5m"
    )
    ax_comp.set_ylabel("Deflex\u00e3o m\u00e1xima [\u00b5m]")
    ax_comp.set_title(f"Comparacao analitica x numerica - {nome_cc(cc)}")
    ax_comp.grid(True)
    ax_comp.legend()

    if w_analitica != 0:
        erro = np.abs(w_num - w_analitica) / abs(w_analitica) * 100
        ax_erro.set_ylabel("Erro relativo [%]")
    else:
        # Sem carregamento, a deflexao analitica e nula.
        erro = np.abs(w_num - w_analitica) * 1e6
        ax_erro.set_ylabel("Erro absoluto [\u00b5m]")

    ax_erro.plot(Ns, erro, "o-")
    ax_erro.set_xlabel("N\u00famero de n\u00f3s internos N")
    ax_erro.set_xticks(Ns)
    ax_erro.grid(True)

    fig_comp.tight_layout()
    plt.show()

# CALCULO PRINCIPAL
def calcular():
    try:
        L = float(entry_L.get())
        E = float(entry_E.get()) * 1e9
        I = float(entry_I.get()) * 1e-8
        N = int(entry_N.get())

        if L <= 0:
            messagebox.showerror("Erro", "O comprimento L deve ser positivo.")
            return

        if E <= 0:
            messagebox.showerror("Erro", "O modulo E deve ser positivo.")
            return

        if I <= 0:
            messagebox.showerror("Erro", "O momento de inercia I deve ser positivo.")
            return

        if N < 4:
            messagebox.showerror("Erro", "Use N >= 4.")
            return

        tipo = tipo_carga.get()
        cc = tipo_cc.get()

        q_val = None
        q0_val = None
        qL_val = None

        if tipo == 1:
            q_val = float(entry_q.get())
            titulo = "Carga Uniforme"

        elif tipo == 2:
            q0_val = 0.0  # Restricao do modelo: q(0) = 0.
            qL_val = float(entry_qL.get())
            titulo = "Carga Triangular Crescente"

        else:
            messagebox.showerror("Erro", "Tipo de carga invalido.")
            return

        x_full, y, y_internal, A, b, q, dx, lam = resolver_mdf(
            L, E, I, N, tipo, cc, q_val, q0_val, qL_val
        )

        titulo_cc = nome_cc(cc)

        resultado.config(
            text=f"Deflex\u00e3o m\u00e1xima = {np.max(np.abs(y)) * 1e6:.3f} \u00b5m"
        )

        y_um = y * 1e6

        ax.clear()
        ax.plot(x_full, y_um, "o-")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("Deflex\u00e3o [\u00b5m]")
        ax.set_title(f"Linha El\u00e1stica da Viga\n{titulo} | {titulo_cc}")
        ax.grid(True)
        ax.invert_yaxis()
        fig.tight_layout()
        canvas.draw()

        abrir_janela_mdf(L, E, I, N, dx, tipo, cc, q, lam, A, b, y_internal, qL_val)

        # Guarda os parametros para executar o grafico sob demanda.
        global ultimo_calculo
        ultimo_calculo = (L, E, I, tipo, cc, q_val, q0_val, qL_val)
        botao_convergencia.config(state="normal")

    except Exception as e:
        messagebox.showerror("Erro", f"Entrada invalida:\n{e}")


# Botao independente para o estudo do refinamento da malha.
ultimo_calculo = None

def abrir_convergencia():
    if ultimo_calculo is None:
        messagebox.showwarning("Aviso", "Calcule a viga antes da comparacao.")
        return
    try:
        plotar_convergencia(*ultimo_calculo)
    except Exception as e:
        messagebox.showerror("Erro", f"Erro na comparacao: {e}")

# INTERFACE TKINTER
janela = tk.Tk()
janela.title("An\u00e1lise de Deflex\u00e3o de Vigas - MDF")
janela.geometry("1100x700")


# -------------------------
# Frame dos parametros
# -------------------------
frame_inputs = ttk.LabelFrame(janela, text="Par\u00e2metros da Viga")
frame_inputs.grid(row=0, column=0, padx=20, pady=20, sticky="n")

ttk.Label(frame_inputs, text="Comprimento L [m]").grid(row=0, column=0, sticky="w", padx=5, pady=5)
entry_L = ttk.Entry(frame_inputs)
entry_L.grid(row=0, column=1, padx=5, pady=5)

ttk.Label(frame_inputs, text="Modulo E [GPa]").grid(row=1, column=0, sticky="w", padx=5, pady=5)
entry_E = ttk.Entry(frame_inputs)
entry_E.grid(row=1, column=1, padx=5, pady=5)

ttk.Label(frame_inputs, text="Momento I [cm^4]").grid(row=2, column=0, sticky="w", padx=5, pady=5)
entry_I = ttk.Entry(frame_inputs)
entry_I.grid(row=2, column=1, padx=5, pady=5)

ttk.Label(frame_inputs, text="N\u00f3s internos N (m\u00edn. 4)").grid(row=3, column=0, sticky="w", padx=5, pady=5)
entry_N = ttk.Entry(frame_inputs)
entry_N.grid(row=3, column=1, padx=5, pady=5)


# -------------------------
# Frame de cargas
# -------------------------
frame_cargas = ttk.LabelFrame(janela, text="Tipo de Carga")
frame_cargas.grid(row=1, column=0, padx=20, pady=10, sticky="n")

tipo_carga = tk.IntVar(value=1)

ttk.Radiobutton(
    frame_cargas,
    text="Uniforme",
    variable=tipo_carga,
    value=1,
    command=atualizar_campos
).grid(row=0, column=0, padx=5, pady=5, sticky="w")

ttk.Radiobutton(
    frame_cargas,
    text="Triangular (q0=0)",
    variable=tipo_carga,
    value=2,
    command=atualizar_campos
).grid(row=0, column=1, padx=5, pady=5, sticky="w")

ttk.Label(frame_cargas, text="q [kN/m]").grid(row=1, column=0, sticky="w", padx=5, pady=5)
entry_q = ttk.Entry(frame_cargas)
entry_q.grid(row=1, column=1, padx=5, pady=5)

ttk.Label(frame_cargas, text="q0 = 0 [kN/m]").grid(row=2, column=0, sticky="w", padx=5, pady=5)
entry_q0 = ttk.Entry(frame_cargas)
entry_q0.grid(row=2, column=1, padx=5, pady=5)

ttk.Label(frame_cargas, text="qL [kN/m]").grid(row=3, column=0, sticky="w", padx=5, pady=5)
entry_qL = ttk.Entry(frame_cargas)
entry_qL.grid(row=3, column=1, padx=5, pady=5)


# -------------------------
# Frame das condicoes de contorno
# -------------------------
frame_cc = ttk.LabelFrame(janela, text="Condi\u00e7\u00e3o de Contorno")
frame_cc.grid(row=2, column=0, padx=20, pady=10, sticky="n")

tipo_cc = tk.IntVar(value=1)

ttk.Radiobutton(
    frame_cc,
    text="Biapoiada",
    variable=tipo_cc,
    value=1,
    command=atualizar_imagem
).grid(row=0, column=0, padx=5, pady=5, sticky="w")

ttk.Radiobutton(
    frame_cc,
    text="Balan\u00e7o (engastada \u00e0 esquerda, livre \u00e0 direita)",
    variable=tipo_cc,
    value=2,
    command=atualizar_imagem
).grid(row=1, column=0, padx=5, pady=5, sticky="w")

ttk.Radiobutton(
    frame_cc,
    text="Bi-engastada",
    variable=tipo_cc,
    value=3,
    command=atualizar_imagem
).grid(row=2, column=0, padx=5, pady=5, sticky="w")


# -------------------------
# Botao de calculo
# -------------------------
ttk.Button(
    janela,
    text="Calcular Deflexao",
    command=calcular
).grid(row=3, column=0, pady=20)


# -------------------------
# Analise de convergencia sob demanda
botao_convergencia = ttk.Button(
    janela,
    text="An\u00e1lise de Converg\u00eancia",
    command=abrir_convergencia,
    state="disabled"
)
botao_convergencia.grid(row=3, column=1, pady=12)

# Resultado
# -------------------------
resultado = ttk.Label(janela, text="Deflex\u00e3o m\u00e1xima [\u00b5m] = ")
resultado.grid(row=4, column=0, pady=10)


# -------------------------
# Frame da imagem
# -------------------------
frame_img = ttk.LabelFrame(janela, text="Esquema da Viga")
frame_img.grid(row=0, column=1, padx=20, pady=20, sticky="n")

label_img = ttk.Label(frame_img, text="Carregando imagem...")
label_img.pack(padx=10, pady=10)


# -------------------------
# Frame do grafico
# -------------------------
frame_grafico = ttk.LabelFrame(janela, text="Gr\u00e1fico de Deflex\u00e3o")
frame_grafico.grid(row=1, column=1, rowspan=4, padx=20, pady=10, sticky="n")

fig = Figure(figsize=(5, 4), dpi=80)
ax = fig.add_subplot(111)
ax.set_xlabel("x [m]")
ax.set_ylabel("Deflex\u00e3o [\u00b5m]")
ax.set_title("Linha El\u00e1stica da Viga")
ax.grid(True)

canvas = FigureCanvasTkAgg(fig, master=frame_grafico)
canvas_widget = canvas.get_tk_widget()
canvas_widget.pack(padx=10, pady=10)


# Inicializacao
atualizar_campos()
atualizar_imagem()

janela.mainloop()