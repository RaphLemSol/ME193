# Voice-over for the stop-action movie

Play `movie/fingernet_movie.mp4` and read each line when its scene starts.
About 2.5 words a second fits; say it your own way.

| Time | Scene | Say |
|---|---|---|
| 0:00 | Title | My safe opens with a finger code. So a neural net I built has to look at this picture and say: three fingers. |
| 0:09 | Pixels | To a computer, a picture is just numbers. The camera picture is shrunk to 64 by 64 pixels, and each pixel has a red, green and blue value. That's 12,288 numbers. |
| 0:21 | Color layers | I split it into its red, green and blue layers and shift the numbers so the average is zero, so a darker room matters less. |
| 0:30 | Convolution | The first layer is a convolution. A filter, a little 5 by 5 grid of weights, slides over every spot in the picture. At each spot it multiplies each weight by the pixel under it and adds them up. A big number means: what this filter looks for is here. |
| 0:48 | 16 filters + ReLU | There are 16 of these filters, so I get 16 maps. Some light up at edges, some at skin, some at the table. Then ReLU sets every negative number to zero, the same activation I used to fit the V. |
| 1:02 | Max pooling | Then max pooling. In every 2 by 2 block it keeps only the biggest number. The map gets half as big, it keeps what was found, and a finger that moves one pixel doesn't change much. |
| 1:17 | Two more layers | Then it does all of that two more times, with 32 filters and then 64. Each layer looks at the one before it, so it goes from edges, to curves, to finger shapes. The pictures get smaller, but there are more of them. |
| 1:33 | Linear layer | At the end, the 64 little maps are laid out in one long line of 4,096 numbers. The linear layer has 6 neurons, one per answer, and each one is a weighted sum of all 4,096. |
| 1:46 | Softmax | Softmax turns those 6 scores into probabilities that add up to one. The biggest one is the answer: three fingers. |
| 1:55 | Loss | How does it learn? The cross-entropy loss is big when the net is wrong, like this 3 it called a 2, and almost zero when it's right and sure. |
| 2:07 | Backpropagation | Backpropagation uses the chain rule to work backward through every layer and find which way to turn each of the 48,934 weights. Gradient descent then takes a small step, just like m and b in my V spreadsheet. |
| 2:21 | Augmentation | To get more out of my pictures, every training picture is randomly turned, shifted, zoomed, flipped and re-lit, so the net learns fingers, not one exact pose. |
| 2:32 | Training | I trained it for 40 epochs on 10,275 pictures, and the loss kept going down. On pictures it never saw, it got about 70% right. Three was the hardest; it often looks like two. |
| 2:46 | The safe | On the safe, each number has to be held for one second, so one bad frame can't count. Three numbers, and if they match the code, the safe opens. |
| 2:58 | End | And that's how FingerNet works. |
| 3:03 | (end) | |
