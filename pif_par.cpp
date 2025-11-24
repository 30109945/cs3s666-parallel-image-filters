// pif_par.cpp — Parallel data-parallel using OpenMP (Gaussian 5x5, Separable, Sobel)
#include <bits/stdc++.h>
#ifdef HAVE_OPENMP
  #include <omp.h>
#endif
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

// --------------- Filters (OpenMP) -------------
static ImageF gaussian5x5_par(const ImageF& src, int maxDOP){
    static const float K[5][5]={
        {1,4,6,4,1},{4,16,24,16,4},{6,24,36,24,6},{4,16,24,16,4},{1,4,6,4,1}
    };
    const float KSUM=256.f; const int R=2;
    ImageF dst{src.w,src.h,vector<float>(src.w*src.h,0)};
    #ifdef HAVE_OPENMP
    #pragma omp parallel for num_threads(maxDOP) schedule(static,128)
    #endif
    for(int y=R;y<src.h-R;y++){
        for(int x=R;x<src.w-R;x++){
            float s=0;
            for(int ky=-R;ky<=R;ky++)
                for(int kx=-R;kx<=R;kx++)
                    s+=src.atc(y+ky,x+kx)*K[ky+R][kx+R];
            dst.at(y,x)=s/KSUM;
        }
    }
    return dst;
}

static ImageF gaussianSeparable_par(const ImageF& src, int maxDOP){
    static const float G[5]={1,4,6,4,1};
    const float SUM=16.f; const int R=2;
    ImageF tmp{src.w,src.h,vector<float>(src.w*src.h,0)};
    ImageF dst{src.w,src.h,vector<float>(src.w*src.h,0)};
    #ifdef HAVE_OPENMP
    #pragma omp parallel for num_threads(maxDOP) schedule(static,128)
    #endif
    for(int y=R;y<src.h-R;y++){
        for(int x=R;x<src.w-R;x++){
            float s=0; for(int k=-R;k<=R;k++) s+=src.atc(y,x+k)*G[k+R];
            tmp.at(y,x)=s/SUM;
        }
    }
    #ifdef HAVE_OPENMP
    #pragma omp parallel for num_threads(maxDOP) schedule(static,128)
    #endif
    for(int y=R;y<src.h-R;y++){
        for(int x=R;x<src.w-R;x++){
            float s=0; for(int k=-R;k<=R;k++) s+=tmp.atc(y+k,x)*G[k+R];
            dst.at(y,x)=s/SUM;
        }
    }
    return dst;
}

static ImageF sobel_par(const ImageF& src, int maxDOP){
    static const int SX[3][3]={{-1,0,1},{-2,0,2},{-1,0,1}};
    static const int SY[3][3]={{-1,-2,-1},{0,0,0},{1,2,1}};
    ImageF dst{src.w,src.h,vector<float>(src.w*src.h,0)};
    #ifdef HAVE_OPENMP
    #pragma omp parallel for num_threads(maxDOP) schedule(static,128)
    #endif
    for(int y=1;y<src.h-1;y++){
        for(int x=1;x<src.w-1;x++){
            float gx=0, gy=0;
            for(int ky=-1;ky<=1;ky++)
              for(int kx=-1;kx<=1;kx++){
                float p=src.atc(y+ky,x+kx);
                gx+=p*SX[ky+1][kx+1];
                gy+=p*SY[ky+1][kx+1];
              }
            dst.at(y,x)=sqrtf(gx*gx+gy*gy);
        }
    }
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

    cout << "PIF (Parallel / OpenMP)\n";
    ImageF img = generateSynthetic(opt.width,opt.height);
    cout << "Using synthetic image: " << opt.width << "x" << opt.height << "\n";

    vector<BenchRow> results;
    bool doBlur  = (opt.filter=="blur"||opt.filter=="both");
    bool doSobel = (opt.filter=="sobel"||opt.filter=="both");

    if (doBlur){
        // Direct 5x5
        cout << "\nGaussian 5x5 (OpenMP)...\n";
        // Also collect a sequential baseline to compute speedup
        vector<double> seq; for(int r=0;r<opt.runs;r++){
            double ms = run_ms([&]{ // local sequential baseline
                // reuse par kernel but run 1 thread by plain loop? We'll call a tiny inline seq here:
                // (duplicating the seq kernel here would bloat; so compute with small call)
                return [&](){
                    static const float K[5][5]={
                      {1,4,6,4,1},{4,16,24,16,4},{6,24,36,24,6},{4,16,24,16,4},{1,4,6,4,1}
                    };
                    const float KSUM=256.f; const int R=2;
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
                }();
            });
            seq.push_back(ms);
        }
        double seq_avg = accumulate(seq.begin(),seq.end(),0.0)/seq.size();

        for(int th: opt.threads){
            vector<double> par;
            for(int r=0;r<opt.runs;r++){
                double ms=run_ms([&]{ return gaussian5x5_par(img, th); });
                par.push_back(ms);
                cout<<"  threads "<<th<<" run "<<r+1<<": "<<ms<<" ms\n";
                appendRawCsv("./results/timings_par.csv","image-filters",img.w,img.h,"blur",5,th,"par",ms);
            }
            double avp=accumulate(par.begin(),par.end(),0.0)/par.size();
            results.push_back({"Gaussian Blur","Parallel (OpenMP th="+to_string(th)+")",avp,
              *min_element(par.begin(),par.end()),*max_element(par.begin(),par.end()),
              seq_avg/avp});
        }

        // Separable
        cout << "\nGaussian Separable 5x1+1x5 (OpenMP)...\n";
        // sequential baseline for separable
        vector<double> sseq; for(int r=0;r<opt.runs;r++){
            double ms=run_ms([&]{ // small inline sequential separable
                static const float G[5]={1,4,6,4,1};
                const float SUM=16.f; const int R=2;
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
            });
            sseq.push_back(ms);
        }
        double sseq_avg = accumulate(sseq.begin(),sseq.end(),0.0)/sseq.size();

        for(int th: opt.threads){
            vector<double> par;
            for(int r=0;r<opt.runs;r++){
                double ms=run_ms([&]{ return gaussianSeparable_par(img, th); });
                par.push_back(ms);
                cout<<"  threads "<<th<<" run "<<r+1<<": "<<ms<<" ms\n";
                appendRawCsv("./results/timings_par.csv","image-filters",img.w,img.h,"blur-separable",5,th,"par",ms);
            }
            double avp=accumulate(par.begin(),par.end(),0.0)/par.size();
            results.push_back({"Gaussian Blur (Separable)","Parallel (OpenMP th="+to_string(th)+")",avp,
              *min_element(par.begin(),par.end()),*max_element(par.begin(),par.end()),
              sseq_avg/avp});
        }
    }

    if (doSobel){
        cout << "\nSobel 3x3 (OpenMP)...\n";
        // sequential baseline
        vector<double> seq; for(int r=0;r<opt.runs;r++){
            double ms=run_ms([&]{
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
            });
            seq.push_back(ms);
        }
        double seq_avg=accumulate(seq.begin(),seq.end(),0.0)/seq.size();

        for(int th: opt.threads){
            vector<double> par;
            for(int r=0;r<opt.runs;r++){
                double ms=run_ms([&]{ return sobel_par(img, th); });
                par.push_back(ms);
                cout<<"  threads "<<th<<" run "<<r+1<<": "<<ms<<" ms\n";
                appendRawCsv("./results/timings_par.csv","image-filters",img.w,img.h,"sobel",3,th,"par",ms);
            }
            double avp=accumulate(par.begin(),par.end(),0.0)/par.size();
            results.push_back({"Sobel Edge Detection","Parallel (OpenMP th="+to_string(th)+")",avp,
              *min_element(par.begin(),par.end()),*max_element(par.begin(),par.end()),
              seq_avg/avp});
        }
    }

    writeSummaryCsv("benchmark_par.csv", results);
    cout << "\nDone. Wrote benchmark_par.csv\n";
    return 0;
}
