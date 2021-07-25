Neural network models are getting better and better everyday with the rapid growth in the computation power of the modern computers. The area of deep learning is not just limited to computer science or image recognition alone but also in a wide variety of fields ranging from medical imaging to legal system. With such application, one might expect high precision machine learning models to be applicable in those areas. For example, consider medical imaging where we can apply deep learning models to recognise if the given x-ray image has a fractured bone. In real time, no doctor / patient would want a faulty report. Hence, a high precision is needed in these areas for the getting a good outcome.

As second and effective application, we can consider deep learning application for self-driving cars. Who would want to sit in car that is equipped with a faulty or low precision model. To make things even more clear, it must be emphasised that even a small error could cause a devastating effect in these applications. We could train a model to detect red traffic signals as STOP sign and reach a precision of 99% and above. But, hold on!! What if the trained model learnt to detect red colors alone as STOP sign instead of detecting red traffic signals. Think of a situation where a car equipped with such a model detects a red colored car as a STOP signal. OOOppppssss!!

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

It can be clearly seen from all the above images that the model expects certain crucial parts of a digit to make the prediction. All these images are generated from the scratch without any given input image. If an input image's high pixel values doesn't align well with high pixel positions of the feature visualized images, there is a chance for incorrect model prediction. This can be clearly understood in the next part (Feature Visualization with input image)

# Feature Visualization with input image
Feature visualization for a CNN model trained for MNIST dataset might not be very much helpful as the dataset images will contain only two colors -black and white. Hence, the feature visualizing images will only contain these two colors with possible interpretation on;y based on the position of high pixel values. But, to certain extent, insight can be gained from these experiments and it will definitely provide a basic idea about feature visualization and its importance in deep learning image recognition.
To begin, lets consider an input image 1 and the top 5 channel excitation in layer 8.

Input Image: ![1](https://user-images.githubusercontent.com/29046579/126890075-4205a63a-f7c6-42a6-a9bb-26830d6b4590.jpg)

output image: <img src="https://user-images.githubusercontent.com/29046579/126890379-25f36646-aac2-4e8c-a417-14d97fe498d7.jpg", width="56", height="56">
