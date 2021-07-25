Neural network models are getting better and better everyday with the rapid growth in the computation power of the modern computers. The area of deep learning is not just limited to computer science or image recognition alone but also in a wide variety of fields ranging from medical imaging to legal system. With such application, one might expect high precision machine learning models to be applicable in those areas. For example, consider medical imaging where we can apply deep learning models to recognise if the given x-ray image has a fractured bone. In real time, no doctor / patient would want a faulty report. Hence, a high precision is needed in these areas for the getting a good outcome.

As second and effective application, we can consider deep learning application for self-driving cars. Who would want to sit in car that is equipped with a faulty or low precision model. To make things even more disturbing, even a small error could cause a devastating effect in these applications. 

So, it is not just about precision!! 
To get a good outcome, the following questions must be answered:
1. how the system is predicting?
2. What caused the system to make its prediction?
3. Does the system look for what we are looking for in an image?
4. Does it consider an important factor or is it looking for merely unnecessary information?

With proper answers to these question, one can improve either the model or the corresponding data-set improvements to train a model for the expected behaviour.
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
Layer-1 and Channel-2:
![feature_visualize_100](https://user-images.githubusercontent.com/29046579/126887956-4450d940-9163-4911-918b-a466642a4737.png)

Layer-1 and Channel-3:
![feature_visualize_100](https://user-images.githubusercontent.com/29046579/126887974-33067ff4-c6a0-4aa1-85c7-2a3952b6477d.png)

Layer-2 and Channel-9:
![feature_visualize_100](https://user-images.githubusercontent.com/29046579/126888000-0bf5d890-2753-48ca-956b-a4ed9e20163f.png)

Layer-3 and Channel-9:
![feature_visualize_100](https://user-images.githubusercontent.com/29046579/126888007-11dcc184-180e-461b-86b8-01058a80f49b.png)

Layer-3 and channel-12:
![feature_visualize_100](https://user-images.githubusercontent.com/29046579/126888022-058c4071-5256-41fe-9186-c722346451d2.png)

Layer-4 and channel-14:
![feature_visualize_100](https://user-images.githubusercontent.com/29046579/126888033-6c3071d6-e00f-4023-8624-9a4f8c2e2fdb.png)

Layer-6 and channel-60:
![feature_visualize_100](https://user-images.githubusercontent.com/29046579/126888067-7736372f-5089-4bd8-8fba-1d584d0be5ad.png)

