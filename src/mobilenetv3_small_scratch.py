import torch
import torch.nn as nn

def make_divisible(v: int, divisor:int=8, min_value: int | None = None) -> int:
    """

    """
    if min_value is None:
        min_value = divisor

    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)

    if new_v < 0.9 * v:
        new_v += divisor

    return new_v

class ConvBNAct(nn.Module):
    """
    Conv2d -> BatchNorm2d -> Activation

    -> BN ajuda a estabilizar treinamento
    -> Activation adiciona não-linearidade
    """

    def __init__(self, in_ch, out_ch, k=3, s=1, p=None, groups=1, act="relu"):
        super().__init__()

        if p is None:
            p = k //2

        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=k,
            stride=s,
            padding=p,
            groups=groups,
            bias=False
        )

        self.bn = nn.BatchNorm2d(out_ch)

        if act == "relu":
            self.act = nn.ReLU(inplace=True)
        elif act == "hswish":
            self.act = nn.Hardswish(inplace=True)
        elif act == "none":
            self.act = nn.Identity()
        else:
            raise ValueError(f"Unknown act: {act}")

    def forward(self, x):
        #fluxo classico Conv -> BN -> Act
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)

        return x

class SqueezeExcite(nn.Module):
    """
    Ideia do SE:
      - "Squeeze": resume cada canal (global average pooling) -> vetor (B, C, 1, 1)
      - "Excite": aprende pesos por canal (gating) para destacar/atenuar canais

    Isso torna o modelo mais "atento" a quais canais são importantes para a imagem.
    """

    def __init__(self, ch:int, se_ratio:float = 0.25):
        super().__init__()

        hidden = max(1, int(ch * se_ratio))
        self.avg = nn.AdaptiveAvgPool2d(1)

        self.fc1 = nn.Conv2d(ch, hidden, kernel_size=1)
        self.fc2 = nn.Conv2d(hidden, ch, kernel_size=1)

        self.act1 = nn.ReLU(inplace=True)

        self.act2 = nn.Hardsigmoid(inplace=True)

    def forward(self, x):

        #squeeze = agrega globalmente
        s = self.avg(x)

        #excite: aprende pesos por canal
        s = self.fc1(s)
        s = self.act1(s)
        s = self.fc2(s)
        s = self.act2(s)

        # re-weight = multiplica canal a canal
        return x * s

class InvertedResidual(nn.Module):
    """
    Bloco central do MobileNetV2/V3 (MBConv):
      1) Expand (1x1): aumenta canais (in_ch -> exp_ch)
      2) Depthwise (kxk): conv por canal (barato) com stride 1 ou 2
      3) (Opcional) SE: recalibra canais
      4) Project (1x1): reduz para out_ch
      5) Skip connection: se stride==1 e in_ch==out_ch

    Por que "inverted"?
      Em CNNs antigas: compress -> conv -> expand.
      Aqui: expand -> depthwise -> project (inverte a lógica de bottleneck).
    """

    def __init__(self, in_ch, out_ch, exp_ch, k, s, use_se, nl):
        super().__init__()
        assert s in (1, 2)

        self.use_res = (s==1 and in_ch == out_ch)

        layers = []

        # 1) expand 1x1 (se necessário)
        # Se exp_ch == in_ch, pula essa etapa
        if exp_ch != in_ch:
            layers.append(
                ConvBNAct(in_ch, exp_ch, k=1, s=1, p=0, act=nl)
            )

        # 2) Depthwise conv: groups=exp_ch faz 1 filtro por canal
        layers.append(
            ConvBNAct(exp_ch, exp_ch, k=k, s=s, groups=exp_ch, act=nl)
        )

        self.block = nn.Sequential(*layers)

        # 3) SE
        self.se = SqueezeExcite(exp_ch) if use_se else nn.Identity()

        # 4 Project 1x1
        self.project = ConvBNAct(exp_ch, out_ch, k=1, s=1, p=0, act="none")

    def forward(self, x):
        out = self.block(x)
        out = self.se(out)
        out = self.project(out)

        if self.use_res:
            out = out + x

        return out

class MobileNetV3Small(nn.Module):
    """
    Implementação pura em torch.nn da ideia do MobileNetV3-Small.

    Componentes:
      - Stem conv
      - Sequência de InvertedResidual blocks com config típica do V3-Small
      - Conv final 1x1 + pooling global
      - Classifier (MLP) -> logits para classes
    """

    def __init__(self, num_classes: int=2, width_mult:float=1.0, dropout: float=0.2):
        super().__init__()

        def c(ch):
            return make_divisible(int(ch * width_mult), 8)

        # Stem (primeira camada): reduz resolução pela metade (stride=2)
        # ---------------------------------------------------------------------
        # Entrada: (B,3,H,W) -> (B,16,H/2,W/2)
        self.stem = ConvBNAct(3, c(16), k=3, s=2, act="hswish")


        # ---------------------------------------------------------------------
        # Config de blocos do MobileNetV3-Small
        # Cada tupla: (kernel, expand_ch, out_ch, use_se, nonlinearity, stride)
        # - stride=2 reduz resolução
        # - use_se ativa SE
        # - nonlinearity: relu ou hswish
        # ---------------------------------------------------------------------
        cfg = [
            # k,  exp, out,  se,    nl,      s
            (3,   16,  16,  True,  "relu",   2),
            (3,   72,  24,  False, "relu",   2),
            (3,   88,  24,  False, "relu",   1),
            (5,   96,  40,  True,  "hswish", 2),
            (5,  240,  40,  True,  "hswish", 1),
            (5,  240,  40,  True,  "hswish", 1),
            (5,  120,  48,  True,  "hswish", 1),
            (5,  144,  48,  True,  "hswish", 1),
            (5,  288,  96,  True,  "hswish", 2),
            (5,  576,  96,  True,  "hswish", 1),
            (5,  576,  96,  True,  "hswish", 1),
        ]

        # ---------------------------------------------------------------------
        # Monta sequência de blocos
        # ---------------------------------------------------------------------
        blocks = []
        in_ch = c(16)
        for (k, exp, out, se, nl, s) in cfg:
            out_ch = c(out)
            exp_ch = c(exp)
            blocks.append(
                InvertedResidual(in_ch, out_ch, exp_ch, k=k, s=s, use_se=se, nl=nl)
            )
            in_ch = out_ch

        self.features = nn.Sequential(*blocks)

        # ---------------------------------------------------------------------
        # "Last stage": conv 1x1 para expandir canais antes do pooling
        # ---------------------------------------------------------------------
        last_ch = c(576)
        self.conv_last = ConvBNAct(in_ch, last_ch, k=1, s=1, p=0, act="hswish")

        # pooling global (H,W -> 1,1)
        self.pool = nn.AdaptiveAvgPool2d(1)

        # ---------------------------------------------------------------------
        # Classifier: pequeno MLP
        # ---------------------------------------------------------------------
        # Flatten: (B,last_ch,1,1) -> (B,last_ch)
        # Linear -> HSwish -> Dropout -> Linear -> logits (B,num_classes)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(last_ch, c(1024)),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(c(1024), num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        """
        Inicialização padrão para convnets:
          - Conv: Kaiming normal
          - BN: gamma=1, beta=0
          - Linear: normal pequena
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        # Entrada x: (B,3,H,W) com valores em [0,1] (após ToTensor)
        x = self.stem(x)          # -> (B,16,H/2,W/2)
        x = self.features(x)      # -> (B,96, ...)
        x = self.conv_last(x)     # -> (B,576, ...)
        x = self.pool(x)          # -> (B,576,1,1)
        x = self.classifier(x)    # -> (B,num_classes)
        return x


# -----------------------------------------------------------------------------
# Quick sanity test (opcional): rode este arquivo diretamente para checar shapes
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    model = MobileNetV3Small(num_classes=2, width_mult=1.0)
    x = torch.randn(4, 3, 224, 224)  # batch=4
    y = model(x)
    print("output shape:", y.shape)  # esperado: (4,2)
