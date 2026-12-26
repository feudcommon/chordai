import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = ConvBlock(in_ch, out_ch)

    def forward(self, x):
        return self.conv(self.pool(x))


class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2)
        self.conv = ConvBlock(in_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        diffY = skip.size(2) - x.size(2)
        diffX = skip.size(3) - x.size(3)
        x = nn.functional.pad(x, [diffX // 2, diffX - diffX // 2,
                                    diffY // 2, diffY - diffY // 2])
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class SeparationUNet(nn.Module):
    """
    Predicts a COMPLEX mask per stem (real + imaginary parts), instead of
    a single real-valued [0,1] magnitude-only mask.

    Why: a complex mask can rotate phase AND scale magnitude, so the model
    can correct the mixture's phase per stem instead of blindly reusing it.
    """
    def __init__(self, in_channels=2, num_stems=4, base_ch=32):
        super().__init__()
        # input channels = stereo(2) x real+imag(2) = 4
        input_ch = in_channels * 2

        self.inc = ConvBlock(input_ch, base_ch)
        self.down1 = Down(base_ch, base_ch * 2)
        self.down2 = Down(base_ch * 2, base_ch * 4)
        self.down3 = Down(base_ch * 4, base_ch * 8)
        self.down4 = Down(base_ch * 8, base_ch * 16)

        self.up1 = Up(base_ch * 16, base_ch * 8)
        self.up2 = Up(base_ch * 8, base_ch * 4)
        self.up3 = Up(base_ch * 4, base_ch * 2)
        self.up4 = Up(base_ch * 2, base_ch)

        # output: for each stem, for each channel, predict REAL and IMAG mask parts
        # num_stems * in_channels * 2 (real+imag)
        self.outc = nn.Conv2d(base_ch, num_stems * in_channels * 2, 1)

        self.num_stems = num_stems
        self.in_channels = in_channels

    def forward(self, x):
        # x: (batch, 4, freq, time) -- real+imag stacked stereo mixture
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        out = self.outc(x)  # (batch, num_stems*in_channels*2, freq, time)

        B, _, F, T = out.shape
        out = out.view(B, self.num_stems, self.in_channels, 2, F, T)

        # tanh keeps mask values roughly bounded (complex masks aren't
        # restricted to [0,1] like magnitude masks, but unbounded values
        # make training unstable, so tanh keeps things sane -- values can
        # still exceed [-1,1] slightly during training but stay controlled)
        out = torch.tanh(out)

        mask_real = out[:, :, :, 0, :, :]  # (batch, stems, channels, freq, time)
        mask_imag = out[:, :, :, 1, :, :]
        return mask_real, mask_imag


def apply_complex_mask(mask_real, mask_imag, mixture_complex):
    """
    Complex multiplication: (a + bi) * (c + di) = (ac - bd) + (ad + bc)i

    mask_real, mask_imag: (batch, stems, channels, freq, time)
    mixture_complex: (batch, channels, freq, time) -- torch complex tensor
    """
    mix_real = mixture_complex.real.unsqueeze(1)  # add stems dim
    mix_imag = mixture_complex.imag.unsqueeze(1)

    stem_real = mask_real * mix_real - mask_imag * mix_imag
    stem_imag = mask_real * mix_imag + mask_imag * mix_real

    stem_complex = torch.complex(stem_real, stem_imag)
    return stem_complex  # (batch, stems, channels, freq, time)