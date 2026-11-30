
import torch
import torch.nn as nn
import torch.nn.functional as F


class LightDehaze_Net(nn.Module):

    def __init__(self):
        super(LightDehaze_Net, self).__init__()

        self.relu = nn.ReLU(inplace=True)

        self.e_conv_layer1 = nn.Conv2d(
            3, 8, 1, 1, 0, bias=True
        )

        self.e_conv_layer2 = nn.Conv2d(
            8, 8, 3, 1, 1, bias=True
        )

        self.e_conv_layer3 = nn.Conv2d(
            8, 8, 5, 1, 2, bias=True
        )

        self.e_conv_layer4 = nn.Conv2d(
            16, 16, 7, 1, 3, bias=True
        )

        self.e_conv_layer5 = nn.Conv2d(
            16, 16, 3, 1, 1, bias=True
        )

        self.e_conv_layer6 = nn.Conv2d(
            16, 16, 3, 1, 1, bias=True
        )

        self.e_conv_layer7 = nn.Conv2d(
            32, 32, 3, 1, 1, bias=True
        )

        self.e_conv_layer8 = nn.Conv2d(
            56, 3, 3, 1, 1, bias=True
        )

    def forward(self, img):

        conv_layer1 = self.relu(
            self.e_conv_layer1(img)
        )

        conv_layer2 = self.relu(
            self.e_conv_layer2(conv_layer1)
        )

        conv_layer3 = self.relu(
            self.e_conv_layer3(conv_layer2)
        )

        # Concatenate Conv1 and Conv3
        concat_layer1 = torch.cat(
            (conv_layer1, conv_layer3), dim=1
        )

        conv_layer4 = self.relu(
            self.e_conv_layer4(concat_layer1)
        )

        conv_layer5 = self.relu(
            self.e_conv_layer5(conv_layer4)
        )

        conv_layer6 = self.relu(
            self.e_conv_layer6(conv_layer5)
        )

        # Concatenate Conv4 and Conv6
        concat_layer2 = torch.cat(
            (conv_layer4, conv_layer6), dim=1
        )

        conv_layer7 = self.relu(
            self.e_conv_layer7(concat_layer2)
        )

        # Concatenate Conv2, Conv5 and Conv7
        concat_layer3 = torch.cat(
            (conv_layer2, conv_layer5, conv_layer7),
            dim=1
        )

        conv_layer8 = self.relu(
            self.e_conv_layer8(concat_layer3)
        )

        # Dehazing reconstruction
        dehaze_image = self.relu(
            (conv_layer8 * img) - conv_layer8 + 1
        )

        return dehaze_image




class Grayscale_LightDehaze_Net(nn.Module):

    def __init__(self):
        super(Grayscale_LightDehaze_Net, self).__init__()

        self.relu = nn.ReLU(inplace=True)

        self.conv1 = nn.Conv2d(
            1, 8, kernel_size=1, stride=1, padding=0
        )

        self.conv2 = nn.Conv2d(
            8, 8, kernel_size=3, stride=1, padding=1
        )

        self.conv3 = nn.Conv2d(
            8, 8, kernel_size=5, stride=1, padding=2
        )

        self.conv4 = nn.Conv2d(
            16, 16, kernel_size=7, stride=1, padding=3
        )

        self.conv5 = nn.Conv2d(
            16, 16, kernel_size=3, stride=1, padding=1
        )

        self.conv6 = nn.Conv2d(
            16, 16, kernel_size=3, stride=1, padding=1
        )

        self.conv7 = nn.Conv2d(
            32, 32, kernel_size=3, stride=1, padding=1
        )

        self.conv8 = nn.Conv2d(
            56, 1, kernel_size=3, stride=1, padding=1
        )

    def forward(self, x):

        conv1 = self.relu(self.conv1(x))
        conv2 = self.relu(self.conv2(conv1))
        conv3 = self.relu(self.conv3(conv2))

        concat1 = torch.cat(
            (conv1, conv3), dim=1
        )

        conv4 = self.relu(self.conv4(concat1))
        conv5 = self.relu(self.conv5(conv4))
        conv6 = self.relu(self.conv6(conv5))

        concat2 = torch.cat(
            (conv4, conv6), dim=1
        )

        conv7 = self.relu(self.conv7(concat2))

        concat3 = torch.cat(
            (conv2, conv5, conv7), dim=1
        )

        conv8 = self.conv8(concat3)

        dehaze_image = F.relu(
            (conv8 * x) - conv8 + 1
        )

        return dehaze_image
