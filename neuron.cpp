#include <bits/stdc++.h>
#include <random>
using namespace std;

const double lr = 0.2;

vector<double> relu(vector<double> z){
    vector<double> ans;
    for(auto x: z){
        ans.push_back(max(0.0,x));
    }
    return ans;
}

vector<double> drelu(vector<double> z){
    vector<double> ans;
    for(auto x: z){
        ans.push_back(x>0);
    }
    return ans;
}

vector<double> same(vector<double> z){
    //for last layer or any where we don't use any proper activ fn
    return z;
}
vector<double> dsame(vector<double> z){
    //for last layer or any where we don't use any proper activ fn
    // return z;
    vector<double> p(z.size(),1);
    return p;
}

// eg weights and functions
/* vary x's b/w -10 & 10??        z1,z2 and y1 only
z1 = 5*x1 + 3*x2 + x3 + 2
z2 = 3*x1 + 5*x2 + 2*x3 + 3
y1 = 2R(z1) + R(z2) + 1
// y2 = 3R(z1) + 2R(z2) + 5
*/

class Neuron {
public:
    int num_inp; string activ_fn;
    vector<double> weights; double bias=0;

    Neuron(int n);
    ~Neuron();

    double feedFwd(vector<double> inp){
        // validate that inp and weights have same size
        if(inp.size()!= this->num_inp){
            cout <<"Need "<<num_inp<<" inputs. Provided only "<<inp.size()<<endl;
            return -1;
        }
        double ans = bias;
        for(int i=0; i< this->num_inp; i++){
            ans += this->weights[i]*inp[i];
        }
        // cout <<"Neuron computed "<<ans<<endl;
        return ans;
    }
};

Neuron::Neuron(int n){
    this->num_inp = n;
    cout << this->num_inp<<endl;
    for(int i=0; i<n; i++){
        //init weights with 0
        this->weights.push_back(10);
    }
    //  *p=  this->weights.begin();
    // cout << *p <<endl;
    for(auto x: this->weights){
        cout << x<<" ";
    }
    cout <<endl;
}

Neuron::~Neuron(){

}

// template <typename T> //later. allow double or int or other datatypes
class Layer {
    //either using neurons or directly
public:
    int num_inp, num_neurons; string activ_fn;
    vector<vector<double>> weights; vector<double> bias;
    vector<double> x, z, az;

    Layer(int nx, int nn, string af){
        this->num_inp = nx;
        this->num_neurons = nn;
        this->activ_fn = af;
        // use either codes for af or check names against available funcs, prolly make a list of activ funcs
        cout << this->num_inp<<" "<<this->num_neurons<<" "<<this->activ_fn<<endl;

        // 1. Obtain a non-deterministic seed from hardware
        std::random_device rd;
        // 2. Seed the Mersenne Twister engine
        std::mt19937 gen(rd());
        // 3. Define the inclusive range (e.g., 1 to 100)
        uniform_real_distribution<double> dist(0.0, 1.0);

        for(int i=0; i<nn; i++){
            bias.push_back(dist(gen));
            // bias.push_back(1);
            // bias.push_back(-3+i*2);
        }

        for(int i=0; i<nx; i++){
            // weights.push_back(vector<double>(nn,0));
            this->weights.push_back({});
            for(int j=0; j<nn; j++){
                this->weights[i].push_back(dist(gen));
                // this->weights[i].push_back(0);
            }
            // weights.push_back({2-i,i+1});
        }
        
        // for(auto y: this->weights){
        //     generate(y.begin(), y.end(), [&](){
        //         return dist(gen);
        //     });
        // }

        for(auto y: this->weights){
            for(double x: y){
                cout << x<<" ";
            } cout << endl;
        }
        // size = nx rows and nn cols = nx X nn
        cout <<endl;
    }

    public:

    void updateWeights(vector<vector<double>> w, vector<double> b){
        this->weights = w;
        this->bias = b;

        // for(auto y: this->weights){
        //     for(double x: y){
        //         cout << x<<" ";
        //     } cout << endl;
        // } 

        // for(auto y: this->bias){
        //     cout <<y<<" bi ";
        // } cout <<endl;
        
    }

    vector<double> feedFwd(vector<double> x){
        if(x.size()!= this->num_inp){
            cout <<"Need "<<num_inp<<" inputs. Provided only "<<x.size()<<endl;
            return {-1.0};
        }
        this->x = x;
        vector<double> ans(num_neurons);
        for(int i=0; i<num_neurons; i++){
            ans[i] = this->bias[i];
            // cout << this->bias[i]<<"::";
            for(int j=0; j<num_inp; j++){
                ans[i] += x[j]*this->weights[j][i];
                // ans.back() += 
                // cout << this->weights[j][i]<<":";
            }
            // cout << ans[i]<<" ";
        }
        // cout <<endl;

        this->z = ans;

        if(this->activ_fn =="relu"){
            this->az = relu(ans);
            
        } else { //default??
            // return ans;
            this->az = ans;
        }
        return this->az;
    }

    vector<double> backProp(vector<double> dL){
        // dL and z's dims should match
        vector<double> dz;
        if(this->activ_fn =="relu"){
            dz = drelu(this->z);
        } else { //default??
            dz = dsame(this->z);
        }

        // for(auto val:dz){
        //     cout <<val<<" ";
        // }cout <<endl;
        // we're starting with a dead neuron lol.

        vector<vector<double>> dw(this->num_inp,vector<double>(this->num_neurons));
        vector<double> dx(this->num_inp,0);

        for(int i=0; i<num_neurons; i++){
            // ans.push_back(bias[i]);
            this->bias[i] -= lr*dz[i]*dL[i];
            // cout << lr*dz[i]*dL[i]<<"dbias"<<this->bias[i]<<endl;
            for(int j=0; j<num_inp; j++){
                // ans[i] += x[j]*this->weights[j][i];
                dw[j][i] = x[j]*dz[i]*dL[i];
                dx[j] += this->weights[j][i]*dz[i]*dL[i];
                // can separate calculating grads from updating but rn doing it right here?

                this->weights[j][i] -= lr*dw[j][i];
            }
        }
        for(auto y: this->weights){
            for(double x: y){
                cout << x<<" ";
            } cout << endl;
        } 
        for(auto y: this->bias){
            cout <<y<<" bi ";
        } cout <<endl;
        // cout << this->bias[0]<<endl;
        cout <<endl;

        return dx;
    }
};

//attempt 1: simple backprop, 2 layers, sgd, hardcoded backprop; only for relu activ
//array of layers
void backprop01(Layer L1, Layer L2, vector<vector<double>> inp, vector<vector<double>> op){
    // num_inp X num_neurons     // nx X nn

    //SGD per point
    for(int iPt=0; iPt<inp.size(); iPt++){
        vector<double> zpred = L1.feedFwd(inp[iPt]);
        vector<double> ypred = L2.feedFwd(zpred);

        double err = 0;

        for(int i=0; i<zpred.size(); i++){
            double erry = 2*(ypred[i] - op[iPt][i]); // del err/ del y
            // L1.bias[i] -= lr * erry * L2.weights[][];
            for(int j=0; j< L1.num_inp; j++){
                L1.weights[j][i] -= lr * erry * inp[iPt][j];
            }
        }

        for(int i=0; i<ypred.size(); i++){
            double erry = 2*(ypred[i] - op[iPt][i]); // del err/ del y
            L2.bias[i] -= lr * erry;
            // or j<zpred.size()
            for(int j=0; j< L2.num_inp; j++){
                L2.weights[j][i] -= lr * erry * zpred[j];
            }
        } // err /= ypred.size();
    }
}

void train(int epochs, vector<vector<double>> x,vector<vector<double>> y, Layer* l){
    vector<int> perm(x.size());
    iota(perm.begin(),perm.end(),1);
    std::random_device rd;
    std::mt19937 gen(rd());

    for(int k=0; k<epochs; k++){
        shuffle(perm.begin(),perm.end(),gen);
        for(auto ind: perm){
            int i = ind-1;
            vector<double> pred = l->feedFwd(x[i]);
            // for(auto val: pred){
            //     cout <<val<<" pred";
            // }cout <<endl;
            // MSE loss = (y-pred[0])^2
            // dL = 2*(y-pred[0])
            vector<double> los,dL;
            for(int j=0; j<l->num_neurons;  j++){
                los.push_back(-y[j][i]+pred[j]);
                dL.push_back(2*los[j]);
                // cout << pred[j]<<", "<<y[j][i]<<" los "<<los[j]<<endl;
            }
            // vector<double> dL = 2*los;
            // cout << dL<<endl;
            l->backProp(los);
        }
    }
}

void trainMultiple(int epochs, vector<vector<double>> x,vector<vector<double>> y, Layer* l1,Layer* l2){
    vector<int> perm(x.size());
    iota(perm.begin(),perm.end(),1);
    std::random_device rd;
    std::mt19937 gen(rd());

    for(int k=0; k<epochs; k++){
        shuffle(perm.begin(),perm.end(),gen);
        for(auto ind: perm){
            int i = ind-1;
            vector<double> pred = l1->feedFwd(x[i]);
            vector<double> final_pred = l2->feedFwd(pred);
            for(auto val: final_pred){
                cout <<val<<" pred";
            }cout <<endl;
            // MSE loss = (y-pred[0])^2
            // dL = 2*(y-pred[0])
            vector<double> los,dL;

            for(int j=0; j<l2->num_neurons;  j++){
                los.push_back(-y[j][i]+final_pred[j]);
                dL.push_back(2*los[j]);
                cout << final_pred[j]<<" "<<y[j][i]<<" lo "<<los[j]<<endl;
            }
            los = l2->backProp(los);
            cout << (los.size()==l1->num_neurons)<<"loss size \n";

            // los={};dL={};
            for(int j=0; j<l1->num_neurons;  j++){
                cout << los[j]<<"los ";
                // los.push_back(-y[j][i]+pred[j]);
                // dL.push_back(2*los[j]);
                // cout << pred[j]<<", "<<y[j][i]<<" los "<<los[j]<<endl;
            } cout << endl;
            // vector<double> dL = 2*los;
            // cout << dL<<endl;
            l1->backProp(los);
        }
    }
}

int main(){
    // Neuron* n1 = new Neuron(5);
    // vector<double> x = {2,4,6,8,10};
    // cout << n1->feedFwd(x);

    // Neuron* andG = new Neuron(2);

    // 2 inps, 1 neuron
    vector<vector<double>> x;
    //  = {{-1,-1},{-1,1},{1,-1},{1,1}};
    // x = {{0,0},{0,-1},{0,1},{-1,-1},{1,0},{1,1},{-1,0},{0,-2},{0,2},{-2,-2},{2,0},{2,2},{-2,0}};
    // vector<double> y = {1,0,1,1,};
    // vector<vector<double>> y = {{-3,-4,-2,-6,-1,0,-5},{-1,-3,1,-4,0,2,-2}};
    vector<vector<double>> y={{}};
    //  = {{0,1,1,0}};
    //  {{-1, -2, 2, -3, 1, 7, -2, -3, 10, -3, 4, 20, -3}};
    Layer* l1 = new Layer(2,2, "same");
    Layer* l21 = new Layer(2,3,"relu");
    Layer* l22 = new Layer(3,1,"same");



    // vector<vector<double>> l21w = {{0.8,0.7,-0.9},{0.6,-0.9,0.7}};
    // vector<vector<double>> l22w = {{-0.5},{0.6},{0.5}};
    // vector<double> l21b = {0.1,0.1,0.1};
    // vector<double> l22b = {0};

    // vector<vector<double>> l21w = {{2,1,1},{1,3,1}};
    // vector<vector<double>> l22w = {{1},{2},{1}};
    // vector<double> l21b = {-1,-2, 2};
    // vector<double> l22b = {-3};
    // l21->updateWeights(l21w,l21b);
    // l22->updateWeights(l22w, l22b);

    for(double i=-5; i<6; i++){
        for(double j=-5; j<6; j++){
            x.push_back({i,j});
            y[0].push_back(l22->feedFwd(l21->feedFwd({i,j}))[0]);
            cout << y[0].back()<<" {"<<i<<", "<<j<<" } | ";
        } cout <<endl;
    }

    // for(auto xx: x){
    //     y[0].push_back(l22->feedFwd(l21->feedFwd(xx))[0]);
    //     cout << y[0].back()<<", ";
    // } cout <<endl;
    

    // vector<double> pred = l21->feedFwd(x);
    // train(30,x,y,l1);
    trainMultiple(500,x,y,l21,l22);
    
    vector<vector<double>> x_test = {{-1,1},{1,-1},{1,1},{0,0}};
    for(auto xx: x_test){
        cout << (l22->feedFwd(l21->feedFwd(xx)))[0] <<" ";
    } cout <<endl;
    

    // for(auto val: l1->weights){
    //     for(auto pp: val){
    //         cout <<pp<<" ";
    //     } cout << endl;
    // }

    return 0;
}

