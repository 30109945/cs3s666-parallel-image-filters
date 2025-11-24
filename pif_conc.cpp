// pif_conc.cpp — Concurrent/task-based using std::thread + work-queue
#include <bits/stdc++.h>
using namespace std;

// ---------------- CLI options ----------------
struct Opts {
    string mode = "all";
    string filter = "both";
    string input;
    int width  = 1920;
    int height = 1080;
    int runs   = 5;
    vector<int> threads = {1,2,4,8};
};
static void splitThreads(const string& s, vector<int>& out){
    out.clear(); string cur;
    for(char c: s){ if(c==','){ if(!cur.empty()){ out.push_back(stoi(cur)); cur.clear(); } }
                    else cur.push_back(c); }
    if(!cur.empty()) out.push_back(stoi(cur));
    sort(out.begin(),out.end()); out.erase(unique(out.begin(),out.end()),out.end());
}
static Opts parseArgs(int argc, char** argv){
    Opts o;
    for(int i=1;i<argc;i++){
        string a(argv[i]);
        if(a.rfind("--",0)!=0 || a.find('=')==string::npos) continue;
        auto k=a.substr(2, a.find('=')-2);
        auto v=a.substr(a.find('=')+1);
        if(k=="mode") o.mode=v;
        else if(k=="filter") o.filter=v;
        else if(k=="input")  o.input=v;
        else if(k=="width")  o.width=stoi(v);
        else if(k=="height") o.height=stoi(v);
        else if(k=="runs")   o.runs=stoi(v);
        else if(k=="threads") splitThreads(v, o.threads);
    }
    return o;
}

// --------------- CSV helpers -----------------
static void appendRawCsv(const string& path,
                         const string& problem, int w, int h,
                         const string& filter, int kernel, int threads,
                         const string& mode, double ms) {
    filesystem::create_directories(filesystem::path(path).parent_path());
    bool exists = filesystem::exists(path);
    ofstream f(path, ios::app);
    if (!exists) f << "problem,width,height,filter,kernel,threads,mode,run_ms\n";
    f << problem << "," << w << "," << h << "," << filter << "," << kernel << ","
      << threads << "," << mode << "," << fixed << setprecision(3) << ms << "\n";
}
struct BenchRow { string algorithm, impl; double avg=0,mn=0,mx=0,speedup=1; };
static void writeSummaryCsv(const string& path, const vector<BenchRow>& rows){
    ofstream f(path);
    f << "Algorithm,Implementation,Average Time (ms),Min Time (ms),Max Time (ms),Speedup\n";
    for (auto& r: rows){
        f << r.algorithm << "," << r.impl << ","
          << fixed << setprecision(2) << r.avg << ","
          << r.mn << "," << r.mx << "," << r.speedup << "\n";
    }
}

// --------------- Image container --------------
struct ImageF {
    int w=0,h=0; vector<float> p;
    float& at(int y,int x){ return p[y*w+x]; }
    float  atc(int y,int x) const { return p[y*w+x]; }
};
static ImageF generateSynthetic(int w,int h){
    ImageF img; img.w=w; img.h=h; img.p.assign(w*h,0);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> U(0.f,1.f);
    for(int y=0;y<h;y++){
        for(int x=0;x<w;x++){
            float cx=w/2.f, cy=h/2.f;
            float dx=x-cx, dy=y-cy;
            float dist = sqrtf(dx*dx+dy*dy);
            float circles = sinf(dist*0.02f)*0.5f+0.5f;
            float noise = U(rng)*0.2f;
            img.at(y,x) = std::clamp(circles+noise, 0.f, 1.f);
        }
    }
    return img;
}

// --------------- Tiny thread pool -------------
class ThreadPool {
public:
    explicit ThreadPool(int n): stop(false){
        n = max(1,n);
        workers.reserve(n);
        for(int i=0;i<n;i++){
            workers.emplace_back([this]{
                for(;;){
                    function<void()> task;
                    {
                        unique_lock<mutex> lk(mx);
                        cv.wait(lk, [&]{ return stop || !q.empty(); });
                        if(stop && q.empty()) return;
                        task = move(q.front()); q.pop();
                    }
                    task();
                }
            });
        }
    }
    ~ThreadPool(){
        {
            lock_guard<mutex> lk(mx);
            stop = true;
        }
        cv.notify_all();
        for(auto& t: workers) t.join();
    }
    void enqueue(function<void()> fn){
        {
            lock_guard<mutex> lk(mx);
            q.push(move(fn));
        }
        cv.notify_one();
    }
    void wait_empty(){
        // crude: spin + sleep until queue empty & all tasks done
        for(;;){
            {
                lock_guard<mutex> lk(mx);
                if(q.empty()) break;
            }
            this_thread::sleep_for(1ms);
        }
        // give workers time to finish last popped tasks
        this_thread::sleep_for(2ms);
    }
private:
    vector<thread> workers;
    queue<function<void()>> q;
    mutex mx;
    condition_variable cv;
    bool stop;
};

// --------------- Filters (concurrent) ---------
// Process rows in chunks via thread-pool tasks
static ImageF gaussian5x5_conc(const ImageF& src, int threads){
    static const float K[5][5]={
        {1,4,6,4,1},{4,16,24,16,4},{6,24,36,24,6},{4,16,24,16,4},{1,4,6,4,1}
    };
    const float KSUM=256.f; const int R=2;
    ImageF dst{src.w,src.h,vector<float>(src.w*src.h,0)};
    ThreadPool pool(threads);
    const int CHUNK=32;
    for(int y0=R; y0<src.h-R; y0+=CHUNK){
        int y1=min(src.h-R, y0+CHUNK);
        pool.enqueue([&, y0,y1]{
            for(int y=y0;y<y1;y++){
                for(int x=R;x<src.w-R;x++){
                    float s=0;
                    for(int ky=-R;ky<=R;ky++)
                      for(int kx=-R;kx<=R;kx++)
                        s+=src.atc(y+ky,x+kx)*K[ky+R][kx+R];
                    dst.at(y,x)=s/KSUM;
                }
            }
        });
    }
    pool.wait_empty();
    return dst;
}

static ImageF gaussianSeparable_conc(const ImageF& src, int threads){
    static const float G[5]={1,4,6,4,1};
    const float SUM=16.f; const int R=2;
    ImageF tmp{src.w,src.h,vector<float>(src.w*src.h,0)};
    ImageF dst{src.w,src.h,vector<float>(src.w*src.h,0)};
    ThreadPool pool(threads);
    const int CHUNK=32;

    // Horizontal pass tasks
    for(int y0=R; y0<src.h-R; y0+=CHUNK){
        int y1=min(src.h-R, y0+CHUNK);
        pool.enqueue([&, y0,y1]{
            for(int y=y0;y<y1;y++){
                for(int x=R;x<src.w-R;x++){
                    float s=0; for(int k=-R;k<=R;k++) s+=src.atc(y,x+k)*G[k+R];
                    tmp.at(y,x)=s/SUM;
                }
            }
        });
    }
    pool.wait_empty();

    // Vertical pass tasks
    for(int y0=R; y0<src.h-R; y0+=CHUNK){
        int y1=min(src.h-R, y0+CHUNK);
        pool.enqueue([&, y0,y1]{
            for(int y=y0;y<y1;y++){
                for(int x=R;x<src.w-R;x++){
                    float s=0; for(int k=-R;k<=R;k++) s+=tmp.atc(y+k,x)*G[k+R];
                    dst.at(y,x)=s/SUM;
                }
            }
        });
    }
    pool.wait_empty();
    return dst;
}

static ImageF sobel_conc(const ImageF& src, int threads){
    static const int SX[3][3]={{-1,0,1},{-2,0,2},{-1,0,1}};
    static const int SY[3][3]={{-1,-2,-1},{0,0,0},{1,2,1}};
    ImageF dst{src.w,src.h,vector<float>(src.w*src.h,0)};
    ThreadPool pool(threads);
    const int R=1, CHUNK=32;
    for(int y0=R; y0<src.h-R; y0+=CHUNK){
        int y1=min(src.h-R, y0+CHUNK);
        pool.enqueue([&, y0,y1]{
            for(int y=y0;y<y1;y++){
                for(int x=R;x<src.w-R;x++){
                    float gx=0,gy=0;
                    for(int ky=-1;ky<=1;ky++)
                      for(int kx=-1;kx<=1;kx++){
                        float p=src.atc(y+ky,x+kx);
                        gx+=p*SX[ky+1][kx+1];
                        gy+=p*SY[ky+1][kx+1];
                      }
                    dst.at(y,x)=sqrtf(gx*gx+gy*gy);
                }
            }
        });
    }
    pool.wait_empty();
    return dst;
}

// --------------- Benchmark helpers ------------
static double run_ms(function<ImageF()> fn){
    auto t0=chrono::steady_clock::now();
    auto out=fn(); (void)out;
    auto t1=chrono::steady_clock::now();
    return chrono::duration<double, milli>(t1-t0).count();
}

int main(int argc, char** argv){
    ios::sync_with_stdio(false);
    Opts opt = parseArgs(argc, argv);

    cout << "PIF (Concurrent / threads)\n";
    ImageF img = generateSynthetic(opt.width,opt.height);
    cout << "Using synthetic image: " << opt.width << "x" << opt.height << "\n";

    vector<BenchRow> results;
    bool doBlur  = (opt.filter=="blur"||opt.filter=="both");
    bool doSobel = (opt.filter=="sobel"||opt.filter=="both");

    if (doBlur){
        // Baseline sequential for speedup
        auto seq_gauss = [&](){
            static const float K[5][5]={
                {1,4,6,4,1},{4,16,24,16,4},{6,24,36,24,6},{4,16,24,16,4},{1,4,6,4,1}
            }; const float KSUM=256.f; const int R=2;
            ImageF dst{img.w,img.h,vector<float>(img.w*img.h,0)};
            for(int y=R;y<img.h-R;y++)
              for(int x=R;x<img.w-R;x++){
                float s=0;
                for(int ky=-R;ky<=R;ky++)
                  for(int kx=-R;kx<=R;kx++)
                    s+=img.atc(y+ky,x+kx)*K[ky+R][kx+R];
                dst.at(y,x)=s/KSUM;
              }
            return dst;
        };
        vector<double> seq; for(int r=0;r<opt.runs;r++){
            double ms=run_ms(seq_gauss); seq.push_back(ms);
        }
        double seq_avg=accumulate(seq.begin(),seq.end(),0.0)/seq.size();

        cout << "\nGaussian 5x5 (concurrent tasks)...\n";
        for(int th: opt.threads){
            vector<double> par; for(int r=0;r<opt.runs;r++){
                double ms=run_ms([&]{ return gaussian5x5_conc(img, th); });
                par.push_back(ms);
                cout<<"  threads "<<th<<" run "<<r+1<<": "<<ms<<" ms\n";
                appendRawCsv("./results/timings_conc.csv","image-filters",img.w,img.h,"blur",5,th,"conc",ms);
            }
            double avp=accumulate(par.begin(),par.end(),0.0)/par.size();
            results.push_back({"Gaussian Blur","Concurrent (threads="+to_string(th)+")",avp,
                *min_element(par.begin(),par.end()),*max_element(par.begin(),par.end()),
                seq_avg/avp});
        }

        // Separable baseline
        auto seq_sep=[&](){
            static const float G[5]={1,4,6,4,1}; const float SUM=16.f; const int R=2;
            ImageF tmp{img.w,img.h,vector<float>(img.w*img.h,0)};
            ImageF dst{img.w,img.h,vector<float>(img.w*img.h,0)};
            for(int y=R;y<img.h-R;y++){
                for(int x=R;x<img.w-R;x++){
                    float s=0; for(int k=-R;k<=R;k++) s+=img.atc(y,x+k)*G[k+R];
                    tmp.at(y,x)=s/SUM;
                }
            }
            for(int y=R;y<img.h-R;y++){
                for(int x=R;x<img.w-R;x++){
                    float s=0; for(int k=-R;k<=R;k++) s+=tmp.atc(y+k,x)*G[k+R];
                    dst.at(y,x)=s/SUM;
                }
            }
            return dst;
        };
        vector<double> sseq; for(int r=0;r<opt.runs;r++){
            double ms=run_ms(seq_sep); sseq.push_back(ms);
        }
        double sseq_avg=accumulate(sseq.begin(),sseq.end(),0.0)/sseq.size();

        cout << "\nGaussian Separable (concurrent tasks)...\n";
        for(int th: opt.threads){
            vector<double> par; for(int r=0;r<opt.runs;r++){
                double ms=run_ms([&]{ return gaussianSeparable_conc(img, th); });
                par.push_back(ms);
                cout<<"  threads "<<th<<" run "<<r+1<<": "<<ms<<" ms\n";
                appendRawCsv("./results/timings_conc.csv","image-filters",img.w,img.h,"blur-separable",5,th,"conc",ms);
            }
            double avp=accumulate(par.begin(),par.end(),0.0)/par.size();
            results.push_back({"Gaussian Blur (Separable)","Concurrent (threads="+to_string(th)+")",avp,
                *min_element(par.begin(),par.end()),*max_element(par.begin(),par.end()),
                sseq_avg/avp});
        }
    }

    if (doSobel){
        // seq baseline
        auto seq_sobel=[&](){
            static const int SX[3][3]={{-1,0,1},{-2,0,2},{-1,0,1}};
            static const int SY[3][3]={{-1,-2,-1},{0,0,0},{1,2,1}};
            ImageF dst{img.w,img.h,vector<float>(img.w*img.h,0)};
            for(int y=1;y<img.h-1;y++)
              for(int x=1;x<img.w-1;x++){
                float gx=0,gy=0;
                for(int ky=-1;ky<=1;ky++)
                  for(int kx=-1;kx<=1;kx++){
                    float p=img.atc(y+ky,x+kx);
                    gx+=p*SX[ky+1][kx+1];
                    gy+=p*SY[ky+1][kx+1];
                  }
                dst.at(y,x)=sqrtf(gx*gx+gy*gy);
              }
            return dst;
        };
        vector<double> seq; for(int r=0;r<opt.runs;r++){
            double ms=run_ms(seq_sobel); seq.push_back(ms);
        }
        double seq_avg=accumulate(seq.begin(),seq.end(),0.0)/seq.size();

        cout << "\nSobel 3x3 (concurrent tasks)...\n";
        for(int th: opt.threads){
            vector<double> par; for(int r=0;r<opt.runs;r++){
                double ms=run_ms([&]{ return sobel_conc(img, th); });
                par.push_back(ms);
                cout<<"  threads "<<th<<" run "<<r+1<<": "<<ms<<" ms\n";
                appendRawCsv("./results/timings_conc.csv","image-filters",img.w,img.h,"sobel",3,th,"conc",ms);
            }
            double avp=accumulate(par.begin(),par.end(),0.0)/par.size();
            results.push_back({"Sobel Edge Detection","Concurrent (threads="+to_string(th)+")",avp,
                *min_element(par.begin(),par.end()),*max_element(par.begin(),par.end()),
                seq_avg/avp});
        }
    }

    writeSummaryCsv("benchmark_conc.csv", results);
    cout << "\nDone. Wrote benchmark_conc.csv\n";
    return 0;
}
