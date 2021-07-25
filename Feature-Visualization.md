Neural network models are getting better and better everyday with the rapid growth in the computation power of the modern computers. The area of deep learning is not just limited to computer science or image recognition alone but also in a wide variety of fields ranging from medical imaging to legal system. With such application, one might expect high precision machine learning models to be applicable in those areas. For example, consider medical imaging where we can apply deep learning models to recognise if the given x-ray image has a fractured bone. In real time, no doctor / patient would want a faulty report. Hence, a high precision is needed in these areas for the getting a good outcome.

As a second and effective application, we can consider deep learning application for self-driving cars. Who would want to sit in car that is equipped with a faulty or low precision model. To make things even more clear, it must be emphasised that even a small error could cause a devastating effect in these applications. We could train a model to detect red traffic signals as a STOP sign and reach a precision of 99% and above. But, hold on!! What if the trained model learnt to detect red color alone as a STOP sign instead of detecting red traffic signals. Think of a situation where a car equipped with such a model detects a red colored car as a STOP signal. Ooooppppssss!!

So, it is not just about precision!! 
To get a good outcome, the following questions must be answered:
1. how the system is predicting?
2. What caused the system to make its prediction?
3. Does the system look for what we are looking for in an image?
4. Does it consider an important factor or is it looking for merely unnecessary information?

With proper answers to these question, one can improve either the model or the corresponding data-set to train a model for the expected behaviour.
The key lies in the growing area of deep learning - **Feature Visualization**. The technique of feature visualization is increasingly used to make a model understandable by humans. The feature visualization by optimization techniques helps us to create an image from scratch that could excite a given layer to a maximum level. We can understand what that particular channel or layer is looking for in an image. 
Say for example, if a model is trained to classify an image as a human or a cat, a particular layer might be excited heavily for fur. So this layer might be interested for an image with fur and it might help the system to classify an image as a Cat. So, if we provide an image with a Cat with a lot of fur, a high activation output from this layer would help the system to make correct classification. Similarly, a particular layer might be interested in the images with fingers/hands/legs (to name few in particular) to classify them as humans.

The interpretability of these channels and layers are very much important for us to understand how the system is working and what it is looking for in the provided image.

How to create feature visualize images?
This could be the next big question!! For given neuron/channel/layer, feature visualization by optimization greatly helps us in generating images from scratch. Remember that the idea is to maximize the output of the given layer/channel/neuron. To keep things simple, we will consider channel feature visualization in the rest of this wiki. 
1. The first step is to generate a random image and feed it to the model.
2. The activation output of all neurons in the particular channel will be considered as error of all those units in the back-propagation.
3. The final step is to proceed with the back-propagation till the input layer. Usually, we will ignore the error of the input units but in feature visualization, we will update the input units based on the errors of it.

After repeating the above steps for few iterations, we can see an image that contains few properties of any of the output images.

# Feature visualization in this project:
All the feature visulization image shown here are for the model **C(16,3)-P2-C(32,3)-P2-C(64,3)-P2-FC512-FC10**
## Feature visualization - Layer and channel wise:
Layer-1, Channel-2:
![feature_visualize_100](https://user-images.githubusercontent.com/29046579/126887956-4450d940-9163-4911-918b-a466642a4737.png)

Layer-1, Channel-3:
![feature_visualize_100](https://user-images.githubusercontent.com/29046579/126887974-33067ff4-c6a0-4aa1-85c7-2a3952b6477d.png)

Layer-2, Channel-9:
![feature_visualize_100](https://user-images.githubusercontent.com/29046579/126888000-0bf5d890-2753-48ca-956b-a4ed9e20163f.png)

Layer-3, Channel-9:
![feature_visualize_100](https://user-images.githubusercontent.com/29046579/126888007-11dcc184-180e-461b-86b8-01058a80f49b.png)

Layer-3, channel-12:
![feature_visualize_100](https://user-images.githubusercontent.com/29046579/126888022-058c4071-5256-41fe-9186-c722346451d2.png)

Layer-4, channel-14:
![feature_visualize_100](https://user-images.githubusercontent.com/29046579/126888033-6c3071d6-e00f-4023-8624-9a4f8c2e2fdb.png)

Layer-6, channel-60:
![feature_visualize_100](https://user-images.githubusercontent.com/29046579/126888067-7736372f-5089-4bd8-8fba-1d584d0be5ad.png)

For MNIST dataset, layer in between input and output layers are not highly interpretable. However, the following feature visualized images of final or output layer would help us in understanding the system expectations for digit recognition.

Layer-8, Channel-0:(Digit:0)
![feature_visualize_100](https://user-images.githubusercontent.com/29046579/126889235-23fc15d3-3759-4bcb-8a4d-891cae9974d1.png) 

Layer-8, Channel-1:(Digit:1)
![feature_visualize_100](https://user-images.githubusercontent.com/29046579/126889287-a49d490b-6f64-4417-ae53-96fd57cb4570.png)

Layer-8, Channel-2:(Digit:2)
![feature_visualize_100](https://user-images.githubusercontent.com/29046579/126889331-282e2db1-40e8-41b2-8ca5-bf29925d7d2b.png)

Layer-8, Channel-3:(Digit:3)
![feature_visualize_100](https://user-images.githubusercontent.com/29046579/126889357-100fd3b5-ff8e-4b5a-9028-4f0342e71865.png)

Layer-8, Channel-4:(Digit:4)
![feature_visualize_100](https://user-images.githubusercontent.com/29046579/126889383-6f5252fc-d331-43fc-911a-3f92d336bb87.png)

Layer-8, Channel-5:(Digit:5)
![feature_visualize_100](https://user-images.githubusercontent.com/29046579/126889436-a51b08fe-6652-4bf7-acd5-b76621e0df25.png)

Layer-8, Channel-6:(Digit:6)
![feature_visualize_100](https://user-images.githubusercontent.com/29046579/126889465-d1db8cbd-26f7-475f-b0c9-a33224f6cb97.png)

Layer-8, Channel-7:(Digit:7)
![feature_visualize_100](https://user-images.githubusercontent.com/29046579/126889530-49c81622-7e4e-4c9f-9385-d59b41565342.png)

Layer-8, Channel-8:(Digit:8)
![feature_visualize_100](https://user-images.githubusercontent.com/29046579/126889577-2bfe1379-5df5-45db-ac99-a9286c03fea5.png)

Layer-8, Channel-9:(Digit:9)
![feature_visualize_100](https://user-images.githubusercontent.com/29046579/126889871-645d9fff-3ee9-4574-b982-67b01eb873af.png)

It can be clearly seen from all the above images that the model expects certain crucial parts of a digit to make the pre4diction. All these images are generated from the scratch without any given input image. If an input image's high pixel values doesn't align well with high pixel positions of the feature visualized images, there is a chance for incorrect model prediction. This can be clearly understood in the next part (Feature Visualization with input image)

# Feature Visualization with input image
Feature visualization for a CNN model trained for MNIST dataset might not be very much helpful as the dataset images will contain only two colors -black and white. Hence, the feature visualizing images will only contain these two colors with possible interpretation on;y based on the position of high pixel values. But, to certain extent, insight can be gained from these experiments and it will definitely provide a basic idea about feature visualization and its importance in deep learning image recognition.
To begin, lets consider an input image 1 and the top 5 channel excitation in layer 8.

Input Image: ![1](https://user-images.githubusercontent.com/29046579/126890075-4205a63a-f7c6-42a6-a9bb-26830d6b4590.jpg)

output image: <img src="https://user-images.githubusercontent.com/29046579/126890379-25f36646-aac2-4e8c-a417-14d97fe498d7.jpg" width="280" height="56">

Based on the above input and output, one can say that the system expects a thick vertical line at the centre to predict a given image as '1' and for the given input, the most part of high input pixel positions are well aligned with the expected high pixel positions of digit 1 as per feature visualizing image. 

To have a good outcome, the following two things are important:
1. high input pixel position must be well-aligned with expected high pixel positions
2. high input pixel positions must not be aligned with expected low pixel positions

The above two things are highly true for input digit-1 and the feature visualizing image of digit-1 and mostly false for input digit-1 and other feature visualizing images.
The output also contains a bar graph depicting the mean activation values of units/channels in the given layer. The value will be high in bar graph only when the above two points are highly satisfied. Sample bar chart for the above example is given as below:
![mean_activation_bar](https://user-images.githubusercontent.com/29046579/126891064-f60ed0bd-04e2-4f92-bd9f-8c948ff0e562.jpg)

Similar result can be observed for all other digits. Few samples are given below:

Input image: ![input](https://user-images.githubusercontent.com/29046579/126891204-c2d628a9-f4f6-43a7-aa97-e4bbc774f4bf.jpg)

Output image: <img src="https://user-images.githubusercontent.com/29046579/126891443-4981ec14-4232-422a-aa4c-036a81fbd006.jpg" width="280" height="56">

Input image: ![input](https://user-images.githubusercontent.com/29046579/126891483-b0f298b1-497c-42c3-9a20-76224fe27e6e.jpg)

output image: <img src="https://user-images.githubusercontent.com/29046579/126891588-38b742d5-fa0a-41ae-a81f-0e7b23403173.jpg" width="280" height="56">

Input Image: ![input](https://user-images.githubusercontent.com/29046579/126891657-9c72adc6-65b3-44cd-b129-2247b7168a51.jpg)

Output image: <img src="https://user-images.githubusercontent.com/29046579/126891857-e6ad59a7-c614-4637-96ab-38fac613ce49.jpg" width="280" height="56">

Input image: ![input](https://user-images.githubusercontent.com/29046579/126892167-206a8a45-7c4a-4533-9d18-fd550d74588e.jpg)

Output image: <img src="https://user-images.githubusercontent.com/29046579/126892188-30c8d67f-869e-435e-92a0-346c82a1af89.jpg" width="280" height="56">

Input image: ![input](https://user-images.githubusercontent.com/29046579/126892313-8a047741-1786-4734-b219-0e339a6b736f.jpg)

Output image: <img src="https://user-images.githubusercontent.com/29046579/126892551-f02afbaa-33c7-4a58-96d6-66a2a3b89018.jpg" width="280" height="56">

Input image: ![input](https://user-images.githubusercontent.com/29046579/126892586-df469acd-14ba-4c4d-ad92-0c8e04f16fd3.jpg)

Output image: <img src="https://user-images.githubusercontent.com/29046579/126892749-7564ae84-a8fa-4c5b-bfec-005a1c7258bd.jpg" width="280" height="56">

Input image: ![input](https://user-images.githubusercontent.com/29046579/126892781-f087b48f-4e3b-4773-8737-fb6c9d2f1b01.jpg)

Output image: <img src="https://user-images.githubusercontent.com/29046579/126892916-0999f7f1-cc9b-479b-9d26-c8de470ba64c.jpg" width="280" height="56">

Now, we should have enough understanding about feature visualization and its usage in understanding how a model works in the process of prediction. If you are not clear about this concept even now, it is okay since it might take time. The links given below might be helpful.
1. [Link1](https://www.youtube.com/watch?v=b27hzEs8YWw)
2. [Link2](https://www.youtube.com/watch?v=McgxRxi2Jqo)
3. [Link3](https://towardsdatascience.com/how-to-visualize-convolutional-features-in-40-lines-of-code-70b7d87b0030)
4. [Link4](https://ai.googleblog.com/2017/11/feature-visualization.html)

So far, we have seen feature visualization for input images that are predicted correctly. Think of its use in wrong predictions. 
Here is where things get really interesting. Certain images can be easily predicted by humans but for a trained model, things might be different. It might have learnt images in some mysterious and incorrect way which could make their predictions vulnerable. Feature visualization can help us interpret the model's outcome and know why the output went wrong.

Here are few examples:

Input image: ![input](https://user-images.githubusercontent.com/29046579/126893306-aa376e65-ad03-4c17-ab72-3c9e9eb91581.jpg)

Output image: <img src="https://user-images.githubusercontent.com/29046579/126893551-f8c3176a-670e-4958-a9f5-d9a4bd04a980.jpg" width="280" height="56">

Bar graph: ![mean_activation_bar](https://user-images.githubusercontent.com/29046579/126893560-db0a94bc-d0f8-40fe-bed2-6faa42f51def.jpg)

From the above bar graph and collage image, it can seen that the provided input image doesn't match with the expected high and low pixel values of digit-4's feature visualizing image. Moreover, digit-9's expected pixel positions has more match than digit-4's expected pixel positions. 
Hence, we can conclude that the model is looking for two vertical lines more than the horizontal line in the digit-4. To be precise, the model is looking for 4's of this <img src="https://user-images.githubusercontent.com/29046579/126893865-8291e2fe-fdcf-4087-be06-8e37a479291b.png" width="28" height="28"> kind than this <img src="https://user-images.githubusercontent.com/29046579/126893874-c9620dd9-b686-478c-acda-888b23df2b35.png" width="28" height="28">
 kins. In contrast to this expectation, the provided input belongs to the latter group. Hence, the prediction went wrong.

Lets look at another 4 which got predicted as 6.

Input image: ![input](https://user-images.githubusercontent.com/29046579/126894028-e5388355-c086-4946-aa74-4cf455bfeaf5.jpg)

Output image: <img src="https://user-images.githubusercontent.com/29046579/126894112-ecb63259-131d-471e-9701-709501910f63.jpg" width="280" height="56">

Bar graph: ![mean_activation_bar](https://user-images.githubusercontent.com/29046579/126894099-b8dbf498-4e50-4d70-afd0-92d355d305fb.jpg)

The input image is 4. But, even for humans this might be little confusing to guess this image. In deep learning, it is okay to have this kind of failures since such images are harder for humans too. The model classifies a number as 6 if most part of high pixel positions matches the parabolic curve similar to the once seen in the above output image. Because of this perfect match, the above input image is classified as 6 instead of 4.

Finally, before reaching the conclusion part, lets have a look at an 8 which got classified as 9.

Input image: ![input](https://user-images.githubusercontent.com/29046579/126894387-94b1e94c-6e64-4265-8bcc-65906c02d423.jpg)

Output image: <img src="https://user-images.githubusercontent.com/29046579/126896128-884e0e3c-939e-4392-97bb-3022f278d92d.jpg" width="280" height="56">

Bar graph:  ![mean_activation_bar](https://user-images.githubusercontent.com/29046579/126894418-17d9b10e-a224-4d60-9fd8-d78084200c46.jpg)

The upper part of the digit-8 provided in the input image matched well with model expectations for digit-9 than the model expectations for digit-8. The system looks for the upper part of the digit-8 slightly above the position at which the upper part of input 8 can be seen. A plausible interpretation of this could be because of the very slight lower part of input digit-8 that might have caused the centre of mass to be above the correct / expected value. This might have moved the position of 8 slightly lower than its actual position.

To conclude, without feature visualization, one might be left with no clue as to why all these predictions went wrong. It helps us in making a deep learning model to be interpreted by humans and provides us an idea of how the model predicts something that is is trained for.
