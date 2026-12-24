import torch


class VisionTransformer(torch.nn.Module):
    def __init__(self, settings):
        super().__init__()
        self.patch = torch.nn.Conv2d(settings["channels"], settings["features"],
                                     kernel_size=settings["patch"], stride=settings["patch"])
        self.position = torch.nn.Parameter(torch.zeros(settings["tokens"], settings["features"]))
        layer = torch.nn.TransformerEncoderLayer(settings["features"], settings["heads"],
                                                 settings["hidden"], dropout=0.0, batch_first=True)
        self.encoder = torch.nn.TransformerEncoder(layer, settings["layers"])
        self.head = torch.nn.Linear(settings["features"], settings["actions"], bias=False)

    def forward(self, images):
        patches = self.patch(images).flatten(2).transpose(1, 2)
        hidden = self.encoder(patches + self.position)
        return self.head(hidden.mean(1))


def build_model(settings):
    return VisionTransformer(settings)
